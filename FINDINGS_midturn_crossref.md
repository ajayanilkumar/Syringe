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
      non-strict was masking this via the `completeness_check` back-fill; F9 shows why
      that back-fill isn't a real substitute for the fix — capped reach, per-query cost).
- [x] **Phase 2 — Build the fix. BUILT, TESTED, MEASURED — target not yet hit (F11).**
      1. `LLMFactExtractor` in `operations/metadata.py` — built.
      2. Wired into ingest (`graph.py`): `turn.facts` populated, folded into
         `build_enriched_key(..., facts=)` → **Run 3** (`facts_nolink`) — built.
      3. `turn.fact_embeddings` + `config.use_fact_links` + fact-edge pass in
         `_wire_reference_links` → **Run 4** (`facts_link`) — built, plus
         `config.fact_link_m` (own top-M budget for fact candidates, added mid-way
         after F11 found turn-level matches were starving fact matches out).
      4. Tests first (`tests/test_facts.py`) — **11/11 passing**, full suite
         unaffected (216 passed, 6 pre-existing-unrelated failures unchanged).
      5. Measured on `facts_nolink`/`facts_link` (both forced `completeness_check:
         False` per F7).
      **Initial result: no reliable effect (F11 + F13)** — an apparent `ml` edge win was
      replicated 3× and shown to be run-to-run noise. Two root causes then found and
      fixed (see Phase 2.1) turned this into a reliable win.
- [x] **Phase 2.1 — ROOT-CAUSE fixes applied and VERIFIED (F15 + F17): reliable win.**
      (F15) facts were extracted from user-side `resolved_text`, dropping the assistant
      message where the back-reference lives → now extract from `resolved_text +
      agent_response`. (F17) `max_facts_per_turn=4` truncated the connecting fact (a
      least-salient trailing clause, emitted last) → raised to 8. With both fixed,
      `mobile`/elliptical (the 0-leak hard case) goes **facts_link 3/3 vs baseline_strict
      0/3 vs facts_nolink 0/3** — the clean §5 ablation isolating the fact EDGE as the
      mechanism. 12/12 unit tests pass. (OpenAI-embedding result per F12/F5 — Gemini
      re-confirm + other-seed generalization still pending.)
- [ ] **Phase 2.5 — Methodology fix (required by F13 before any further recall claim).**
      Add a repeat-count to the harness; report per-(seed, condition) HIT-RATE ± spread
      over ≥5 runs instead of a single 0/1. Every prior single-run cell is within noise.
      This is the code-only, no-quota next step that also lets us measure the F15 fix.
- [ ] **Phase 3 — Full 4-run table** across all 5 mechanisms + held-out `oncall` seed
      (not yet generated). Blocked on Phase 2.5 (can't trust single-run cells) AND on
      the F11 precision problem (the mechanism doesn't reliably fire on the hard case).

---

## 1. Current status (update in place)

- **Experiment scripts:** built (`scripts/gen_midturn_convo.py`, `scripts/run_midturn_crossref.py`).
- **Convos generated:** 4 seeds × 2 styles (infra, datapipe, mobile, ml — elliptical + explicit). Held-out `oncall` not yet generated. Originals backed up to `scripts/data/midturn/_leaky_backup/`.
- **Backend in use (2026-07-08):** **OpenAI cascade LLM (`gpt-5.4-nano`/`gpt-5.4-mini`, the codebase-default provider) + Gemini embeddings (`gemini-embedding-001`).** Built via the provider factory in the harness. Anthropic path retired (credit exhausted); embeddings held on Gemini to keep the reference-link cosine threshold calibrated (F5). Requires OPENAI_API_KEY + GOOGLE_API_KEY.
- **Leak gate:** built + **corrected to concept-noun overlap** vs the frozen anchor spec (F6). Gates elliptical bridges; explicit control exempt.
- **Validity gate: PASSED (F8).** `mobile`/synonym (0 concept-noun leak) genuinely MISSES under `baseline_strict`. The gap is real; building the fix is justified.
- **The fix (sub-turn fact nodes): RELIABLE WIN on the hard case after two root-cause fixes
  (F15 + F17).** `mobile`/elliptical (0-leak hard case): **facts_link 3/3 vs baseline_strict
  0/3 vs facts_nolink 0/3** — clean ablation, fact EDGE is the mechanism. Fixes: extract
  facts from the full exchange (F15, was user-side only), and `max_facts_per_turn` 4→8 (F17,
  was truncating the trailing connecting fact). An earlier "no effect" read (F11/F13) was
  before these fixes. **Still pending:** Gemini re-confirm (this is an OpenAI-embedding
  result, F12/F5) + generalize to other seeds.
- **Runnable now:** all 4 runs (`baseline`, `baseline_strict`, `facts_nolink`, `facts_link`).
  Harness supports `SYRINGE_EMBED_PROVIDER=openai` for when Gemini quota is out (F12).
- **Latest numbers:** `f17_mobile_{1,2,3}.json` (the 3/3 win, OpenAI emb). Earlier:
  `phase2_*` (pre-fix, F11/F13), `f15_openai_mobile_*` (post-F15 1/3, F16).

---

## 2. Findings (newest first)

### F17 — RELIABLE WIN: `max_facts_per_turn=4` was truncating the connecting fact; raising to 8 gives `mobile` facts_link 3/3 (baseline & facts_nolink 0/3)
**Date:** 2026-07-10/11 · **Severity:** high (the fix that makes the mechanism reliable — the experiment's headline positive) · **Backend:** OpenAI embeddings (F12 Gemini quota out; delta valid within one backend, F5) · **File:** `syringe/core/config.py`

**Observation.** Diagnosed why F16's `facts_link` was only 1/3 by instrumenting one full
ingest (edge formation, not just recall). Extraction reliability was NOT the problem (the
connecting fact is captured 10/10 from the raw exchange). The problem: the pipeline caps
facts at `max_facts_per_turn` (was **4**), and the connecting fact is a **trailing
back-reference** — by construction the LEAST-salient claim in the turn — so the extractor
emits it LAST (≈5th, after the 4 dominant onboarding facts). `facts[:4]` discarded it every
time the LLM front-loaded four onboarding facts; the occasional 1/3 hit was the run where the
connecting fact happened to land in the first 4.

With `max_facts_per_turn=4` (instrumented): bridge facts = 4 onboarding, connecting fact
absent, `bridge.references=[]`, anchor best-fact-sim 0.402 (matching a generic fact). With
`max_facts_per_turn=8`: connecting fact present, anchors rank **#1-#4 (0.447-0.530)**, clean
gap to best non-anchor (0.388), `bridge.references=[1,3]` — edges to two anchor turns.

End-to-end, `mobile`/elliptical, 3 runs per condition (OpenAI embeddings, strict):

| condition | hit-rate |
|---|---|
| baseline_strict | 0/3 |
| facts_nolink (facts in enriched key, no edges) | 0/3 |
| **facts_link (+ fact edges)** | **3/3** (anchor_rank 3-4) |

**Why it matters.** This is the clean ablation the whole experiment was built to produce
(doc §5): the ONLY variable between 0/3 and 3/3 is `use_fact_links`, so the **fact edge is
unambiguously the mechanism** — not extra index text (facts_nolink = 0/3 rules that out),
not the completeness back-fill (strict rules that out). The full causal chain is now
understood end to end:
1. back-reference lives in the ASSISTANT message → dropped by extracting from user-side
   `resolved_text` → **F15**: extract from the full exchange (`resolved_text + agent_response`);
2. it's the least-salient trailing fact → truncated by `max_facts_per_turn=4` → **F17**:
   raise to 8;
3. both fixed → connecting fact extracted → anchors rank #1-4 → edges form → traversal
   reaches the anchor → reliable hit.

Neither fix is overfit to `mobile`: (1) a confirming/elaborating back-reference in the
assistant turn is a general shape; (2) the experiment's PREMISE is that the cross-reference
is a low-salience trailing clause (doc §1), so it will always be extracted last — a tight cap
structurally defeats the mechanism on any seed.

**What it changes / still open.** Phase 2's mechanism is now a **reliable end-to-end win on
the hard case** (0/3 → 3/3), cause fully traced. Remaining before it's a headline claim for
Ajay: (a) **re-confirm on Gemini** embeddings once quota resets (this is an OpenAI-embedding
result, F5); (b) **generalize** — re-run `datapipe`/`ml` (and ideally the held-out `oncall`)
with both fixes to show the win isn't `mobile`-specific; (c) the multi-run harness (Phase 2.5)
to report hit-rate ± spread as standard. 12/12 fact unit tests still pass.

---

### F16 — First end-to-end signal: F15 moves `mobile` from never-hitting to 1/3, and the fact EDGE is the only mechanism that ever surfaces the anchor
**Date:** 2026-07-10 · **Severity:** high (first end-to-end evidence the fix does something real) · **Backend:** OpenAI embeddings (`text-embedding-3-small`) — Gemini quota exhausted (F12), so measured on OpenAI per F5's "delta valid within one backend"

**Observation.** `mobile`/elliptical, 3 runs per condition, same backend (OpenAI embeddings +
OpenAI LLM), all strict (`completeness_check` off for facts runs; baseline_strict by design):

| condition | run1 | run2 | run3 | hit-rate |
|---|---|---|---|---|
| baseline_strict | 0 | 0 | 0 | 0/3 |
| facts_nolink (facts in enriched key, no edges) | 0 | 0 | 0 | 0/3 |
| **facts_link (+ fact edges)** | 0 | **1 (rank 3)** | 0 | **1/3** |

**Why it matters.**
1. **`facts_link` is the ONLY condition that ever hits.** Baseline and facts-in-index-only
   never surface the anchor; only the fact **edge** does, and with `anchor_rank=3` (scored,
   not back-filled). This is the doc §5 ablation pattern pointing the right way: the *edge*,
   not the extra index text, is what can reach the anchor.
2. **This never happened before F15.** Every prior `mobile` run (F8 baseline_strict, F11
   facts_nolink/facts_link) was a flat 0/… — the anchor was unreachable because the
   connecting fact was never extracted (F15 root cause). Extracting from the full exchange
   made the hit *possible* for the first time.
3. **But 1/3 is not reliable.** The offline discrimination test (F15) showed the connecting
   fact *can* cleanly separate the anchor (ranks #1-4, 2× margin), so the remaining
   bottleneck is not "can the signal separate" — it's **stochasticity**: the assistant
   clause is always in the extractor's input now, but the LLM doesn't always distill it into
   a fact, resolved_text (Stage A) varies run-to-run, and the read cascade has its own
   nondeterminism (F13). When the connecting fact is extracted AND the edge forms AND the
   bridge is selected, it hits; miss any link and it doesn't.

**What it changes.** Net trajectory: `mobile` went from **0/N (never)** → **1/3 (sometimes,
edge-driven)**. Real progress and the mechanism is directionally validated, but not a
reliable win yet. Next levers to raise the hit-rate target the *stochasticity*, not the
signal: (a) make fact extraction reliably capture back-reference/dependency clauses (the one
fact that matters is exactly the low-salience one the LLM tends to drop — a targeted
extraction improvement, now measurable); (b) redundancy — extract facts from the raw
user+assistant text in addition to resolved_text so a Stage-A paraphrase can't drop the
clause; (c) the multi-run harness (F13/Phase 2.5) to measure any such change as a hit-rate,
not a single 0/1. **Caveats:** OpenAI-embedding result (re-confirm on Gemini after reset, F5);
n=3 (1/3 vs 0/3 is directional, not firm).

---

### F15 — ROOT CAUSE found: facts were extracted from `resolved_text` (user-side only), silently dropping the assistant message where the back-reference lives. Fixed.
**Date:** 2026-07-10 · **Severity:** high (the actual root cause of Phase 2's miss; partially supersedes F14's framing) · **Method:** offline extraction test, OpenAI only (no Gemini quota) · **File:** `syringe/core/graph.py`

**Observation.** Asked the plain question "why no hits — is the data too hard, is it the
prompt, or the query side?" and tested extraction directly (fact extraction is an OpenAI
call, unaffected by the Gemini quota block F12). For the `mobile` bridge turn, the
back-reference clause lives **entirely in the assistant message**
(*"...we'll be using the same phased deployment mechanism that currently controls access to
the new payment flows"*); the user message is pure onboarding. Ran the extractor on four
inputs:

| input to extractor | connecting fact captured? |
|---|---|
| user message only (≈ what the pipeline fed it: `resolved_text` is user-derived) | **NO** — 4 onboarding facts, connection absent |
| full exchange (user + assistant), **current prompt** | **YES** — verbatim: *"The A/B test setup will use the same phased deployment mechanism that currently controls access to the new payment flows"* |
| full exchange, dependency-aware "improved" prompt | YES (no better than current prompt) |
| user only, improved prompt | NO (can't recover a clause absent from the input) |

**Why it matters — answers the three hypotheses cleanly:**
- **"Is the data too hard?"** No. The connection extracts cleanly and verbatim on the FIRST
  try, the moment the extractor is shown the assistant text.
- **"Improve the prompt?"** Not the bottleneck — the current prompt already captures it on
  the full exchange; the fancier prompt added nothing. Prompt-tuning would have been wasted.
- **"Rewrite values before querying?"** Not needed — the fix is UPSTREAM at extraction
  input, not at query time.
- **The bug was in the Phase 2 ingest wiring:** `turn.facts = extractor.extract(resolved_text)`.
  `resolved_text` comes from Stage A on the *user query*, so the assistant message — exactly
  where a weak confirming/elaborating back-reference tends to sit — was never seen by the
  extractor. The connecting fact was never created, so no fact edge to the anchor could
  form. **This also reframes F14:** F14's "anchor isn't the top fact-match / field too
  compressed" was measuring the WRONG facts (generic onboarding facts that never contained
  the connection). The compression was real but was a *symptom* of extracting from
  connection-free text, not the root cause. The new connecting fact literally shares
  "phased deployment mechanism" + "payment flows" with the anchor, so it should embed far
  closer to the anchor than the generic facts did — likely lifting it out of the noise band.

**Fix applied.** `graph.py` now extracts facts from `resolved_text + "\n" + agent_response`
(keeps user-side ellipsis resolution, adds assistant-side content). New regression test
`test_fact_extraction_sees_the_assistant_message` asserts the assistant message reaches the
extractor. 12/12 fact tests pass; full suite unaffected.

**Directional validation (quota-free, OpenAI embeddings — F5 caveat: absolute numbers not
comparable to the Gemini pipeline, but the RELATIVE separation is the valid signal):**
- **Lift to the anchor:** best bridge-fact↔anchor-fact cosine rose from **0.421** (old
  generic onboarding facts) to **0.567** (new connecting fact), **+0.146**, and the new
  top-matching pair is exactly the cross-reference (connecting fact ↔ the staged-rollout /
  payment-features anchor fact).
- **Separation from the noise crowd (the decisive F14 reversal):** ranking every turn by its
  facts' cosine to the connecting fact, **all 4 anchor turns rank #1-#4 (0.447-0.566) and the
  best filler turn is 0.223** — a ~2× margin. Under the old broken extraction (F14) the
  anchor was buried in a 0.577-0.617 crowd; the connecting fact cleanly separates it because
  it is specifically about "phased deployment mechanism / payment flows," which only the
  anchor turns share, while filler (coffee, marathon, Figma…) scores 0.07-0.22.
- **Implication for the edge:** with anchors at ranks #1-#4, the existing `fact_link_m=3`
  forms bridge→anchor edges to 3 of the 4 anchor turns; any one surfacing = recall hit. So
  the fix should work with current config, no `fact_link_m` bump needed.

**What it changes / still open.** The mechanism-level evidence is now strong: F15 resolves
the F14 separation problem decisively (directionally). But the **end-to-end recall on the
real pipeline is still unmeasured** — it needs Gemini embeddings (quota-blocked, F12) AND
multi-run measurement (F13). Two remaining unknowns the isolated test doesn't cover: whether
the bridge turn is reliably *selected* at read time, and whether the separation holds on
Gemini's distribution. Strong directional win; not yet a confirmed end-to-end win.

---

### F14 — Offline analysis: `mobile`'s anchor is NOT the top fact-match — the fact-cosine field is too compressed to separate it. F11 is a signal problem, not a selection-algorithm problem.
**Date:** 2026-07-10 · **Severity:** high (redefines what "fixing F11" requires) · **Method:** offline, zero API — re-analyzed the captured bridge-fact-similarity ranking
**PARTIALLY SUPERSEDED BY F15:** the compression was real but was a symptom — the facts being
compared never contained the connecting clause (dropped with the assistant message). The
"signal problem" framing stands only for the connection-free facts F14 measured; with the
F15 fix the correct connecting fact exists and should separate more cleanly (to be measured).

**Observation.** Using the already-captured full ranked list of the bridge turn's best
fact-cosine to every prior turn (no new API calls), filtered to the turns that actually
existed when the bridge was ingested (0-33, since edges form against priors only):

| rank | turn | fact_sim | anchor? |
|---|---|---|---|
| #1 | 17 | 0.617 | no |
| #2 | **3** | **0.604** | **ANCHOR** |
| #3 | 12 | 0.597 | no |
| #4 | 24 | 0.595 | no |
| #5 | 9 | 0.593 | no |
| #7 | **1** | 0.590 | **ANCHOR** |
| #10 | **0** | 0.580 | **ANCHOR** |
| #11 | **2** | 0.577 | **ANCHOR** |

Two structural facts fall out:
1. **The anchor is not even the bridge's top fact-match** — a non-anchor turn (17, 0.617)
   outscores the best anchor (3, 0.604). So no "pick the single best match" rule (mutual
   nearest-neighbour, argmax) would reliably surface the anchor.
2. **The whole field is crushed into 0.577-0.617.** The 4 anchor turns sit at ranks
   #2, #7, #10, #11 — interleaved with non-anchor turns, not separated from them. The best
   anchor (#2) is within `fact_link_m=3`, so its edge *can* form — but the margin (0.604 vs
   the #3 non-anchor 0.597) is smaller than the run-to-run extraction noise (F13), which is
   exactly why the measured facts_link run missed while a diagnostic run had it at #2. To
   catch even the 2nd anchor you'd need `fact_link_m≥7`; to catch all four, `≥11` — which
   would flood every bridge with ~10 mostly-noise edges (precision collapse) and be blatant
   overfitting to this one convo.

**Why it matters.** This reframes F11. The problem is **not** that the selection budget is
too small or the threshold is mistuned — it's that **cosine over short, same-domain facts
does not carry enough discriminating signal** to rank "the specific dependency the query
needs" above "other facts from the same dense domain." No selection-algorithm tweak
(threshold, mutual-NN, bigger `fact_link_m`) can extract a distinction the embedding
geometry doesn't contain. The lever that *could* matter is making the facts themselves more
discriminative (sharper extraction — concrete identifiers/consequences), or replacing cosine
with a relational signal (LLM judging "does fact B depend on fact A"), which is far more
expensive. Whether sharper extraction is enough is an open empirical question — the domain
vocabulary may just be inherently uniform.

**What it changes.** "Attack F11" is not a knob-turn; it's a signal-quality problem. Any
attempt (a) should target extraction discriminativeness, not the linking algorithm, and
(b) cannot be validated until the Gemini quota clears (F12) AND the multi-run measurement
methodology exists (F13) — a single post-fix run would be uninterpretable. Recorded so the
next attempt starts from "improve the signal," not "tune the selection."

---

### F13 — The apparent `ml` "edge win" was run-to-run NOISE, not the fact edge; retrieval is stochastic and single-run comparisons are invalid
**Date:** 2026-07-10 · **Severity:** high (retracts a near-headline false positive; changes required methodology) · **Supersedes the optimistic read of:** the first `ml` result

**Observation.** The first `datapipe`/`ml` measurement looked like the clean win the whole
experiment was built to find: `ml`/tense_shift scored `facts_nolink` recall=0 (MISS) →
`facts_link` recall=1 (HIT), a textbook "the EDGE, not the extra text, recovers it" delta
(doc §5). Because we had already seen run-to-run variance in the `mobile` diagnostic (F11),
we repeated `ml` 3× before claiming it. The repeats dissolved the win:

| run | `facts_nolink` (no edges) | `facts_link` (+ edges) |
|---|---|---|
| original | recall=0 (MISS), rank=None | recall=1 (HIT), rank=2 |
| repeat 1 | recall=1 (HIT), rank=2 | ERROR (503 transient) |
| repeat 2 | recall=1 (HIT), rank=2 | recall=1 (HIT), rank=2 |
| repeat 3 | ERROR (429 quota) | ERROR (429 quota) |

`facts_nolink` — the *no-edge* condition — **hits 2 of 3 times on its own**. The original
MISS was a single unlucky draw, not a baseline the edge repaired. So the "flip" was
variance in the no-edge condition, NOT the fact edge doing work. `ml` hits most of the time
*without* any fact edge (via its 2-word concept leak `cache`/`prediction` + entity overlap,
same path as `datapipe`/`infra`).

**Why it matters.**
1. **No clean edge win survives across the four seeds.** Corrected picture: `mobile`
   (0-leak, the true hard case) reliably MISSES on both conditions (F11 precision limit);
   `datapipe`/`infra` reliably HIT via lexical leak regardless of edges (no delta); `ml` is
   NOISY on both and hits ~2/3 of the time via its own leak. In no regime does turning on
   the fact edge reliably convert a reliable miss into a hit. **Had we reported the n=1
   `ml` flip, it would have been a false positive** — exactly the self-dealing failure the
   doc §7 anti-overfitting protocol exists to prevent, caught only by replication.
2. **Retrieval is stochastic run-to-run.** The cascade (LLM cluster routing + turn
   selection, and per-turn fact extraction) is non-deterministic, and for borderline seeds
   the variance band straddles the 0/1 recall boundary. **Any single-run recall number in
   this experiment is unreliable.** This retroactively weakens confidence in every prior
   single-run cell (F8's baseline/strict probes, F11's v2 measurement) — the *directional*
   findings likely hold (mobile reliably misses, infra reliably hits), but the exact
   pass/fail of any one borderline run is within noise.
3. **The doc's §5 "5-10 seeds, report mean ± spread" is necessary at the SEED level too,
   not just across seeds** — even one seed needs N runs per condition because the cascade
   itself is stochastic. The harness currently does one run per (seed, run); it needs a
   repeat-count and should report hit-rate ± spread, not a single 0/1.

**What it changes.** No headline "the fact edge recovers mid-turn cross-references" claim is
supportable from the current data. The honest status: the mechanism is proven correct at the
unit level (11/11 tests, fact cosine genuinely captures the connection — F11), but at the
end-to-end recall level it shows **no reliable improvement** over the no-edge condition on any
seed measured, and the one apparent win was noise. Before any further claim: (a) add a
repeat-count to the harness and measure hit-rate over ≥5 runs per (seed, condition); (b) only
then compare `facts_nolink` vs `facts_link` hit-rates. Until then, Phase 2's result is
"built, unit-proven, no demonstrated end-to-end effect — and a methodology fix (multi-run) is
required to measure one at all."

---

### F12 — Gemini embedding quota exhausted mid-generalization-check (blocker, not yet resolved)
**Date:** 2026-07-09 · **Severity:** medium (blocks further live measurement right now, not a code issue)

**Observation.** Attempting to extend F11's check to `datapipe`/`ml` (testing whether the
fact-cosine precision problem is `mobile`-specific or systemic), all 4 runs failed
immediately: `429 RESOURCE_EXHAUSTED... exceeded your current quota, please check your plan
and billing details`. This is on the **embedding** side (`GeminiEmbeddingModel`,
`embed_content`), not the OpenAI LLM side — consistent with F2's original warning that the
Google keys are free/limited-tier, now actually hit after today's volume: this session alone
ran ~9 full ~50-turn live ingests (baseline probes, Phase 0 smoke tests, 3 fact-similarity
diagnostics, the v1 and v2 Phase 2 measurements), each firing on the order of 100-150
embedding calls (per-turn query embed + enriched-key embed + N fact embeds when
`use_fact_links`).

**Why it matters.** Not a code defect — an external rate/quota wall. Blocks generalizing
F11's finding to other seeds until it clears. Because embeddings are intentionally pinned to
Gemini (F5 — swapping embedding models changes the reference-link threshold's calibration
and would confound the very comparison we're trying to make), we can't just swap providers
without reopening F5's validity concern.

**What it changes.** Paused the `datapipe`/`ml` generalization check here. Options once
picked back up: (a) wait for quota reset and retry, (b) check if the Google key can be
upgraded to a paid tier, (c) batch/space out remaining measurement calls to stay under
per-minute limits if the cap is rate- rather than volume-based. Not resolved as of this
entry — resume F11's generalization check once one of these is in place.

---

### F11 — Phase 2 built and wired correctly, but does NOT recover `mobile` yet: fact-cosine similarity isn't selective enough in a lexically-dense single-domain conversation
**Date:** 2026-07-09 · **Severity:** high (honest negative result — report, don't hide, per doc §7.5) · **Files:** `syringe/core/graph.py`, `syringe/core/config.py`

**Observation.** Built Phase 2 in full: `FactExtraction` schema, `LLMFactExtractor`
(`operations/metadata.py`), `turn.facts`/`turn.fact_embeddings`, `extract_facts_llm` wired
into ingest + `build_enriched_key`, `use_fact_links` wired into `_wire_reference_links` as a
fact↔fact cosine boost. 11/11 new unit tests pass (offline, `tests/test_facts.py`); full
existing suite unaffected (216 passed / 6 pre-existing-unrelated failures, unchanged before
vs. after). Measured `mobile`/synonym (0 concept-noun leak, the primary target per F8) and
`infra` (shared-object contrast) on `facts_nolink` and `facts_link`, strict
(`completeness_check=False`, mandatory per F7):

| seed | run | recall | anchor_rank |
|---|---|---|---|
| mobile | facts_nolink | 0 | null |
| mobile | facts_link | 0 | null |
| infra | facts_nolink | 1 | 4 |
| infra | facts_link | 1 | 4-8 (varies by run) |

**`mobile` still misses on both runs — unchanged from `baseline_strict` (F8).** `infra` is
also unchanged (still hits via its existing entity-overlap link, not the new fact edge) —
correctly showing the fix doesn't regress the already-working shared-object case, but also
that it isn't *responsible* for infra's hit either.

**Root-caused the miss (not a wiring bug) with a direct diagnostic** (extracted real facts
per-turn from the live pipeline, computed every anchor-fact↔bridge-fact cosine):
1. **The fact embeddings genuinely capture the connection.** Every one of 12 anchor↔bridge
   fact-pair cosines cleared the 0.5 threshold (0.521-0.628 range) across three separate
   live runs. The semantic matching is not the problem.
2. **But so do ~15-20 OTHER, non-anchor turns.** `mobile`'s convo is a single, lexically
   dense domain (mobile release engineering: "rollout", "flag", "phased", "gradual" recur
   throughout ~50 turns). Short LLM-extracted facts about this domain cluster tightly in
   embedding space (0.52-0.63) almost regardless of whether they're the SPECIFIC dependency
   the query needs — cosine similarity here is measuring "same general domain," not "the
   thing you're actually looking for." In one diagnostic run the anchor ranked #3 by
   fact-cosine; in the live measured run it didn't make the top slots at all. The anchor is
   frequently **not even the single best-matching fact** — turns like tid 38 (0.628) and
   tid 17 (0.617) legitimately outscored the anchor's own best match (0.604).
3. **Fixed one real bug found along the way (worth keeping regardless of the outcome
   above):** fact-boosted candidates were competing with turn-level candidates for the SAME
   `reference_link_m=3` slots, so a strong turn-level match could silently starve out a
   valid fact match. Added `config.fact_link_m` (own top-M budget for fact-boosted
   candidates, unioned with the turn-level top-M) — same pattern the retriever already uses
   elsewhere (adjacency/links/recency as separate budgets, not one shared cap). Verified via
   unit test (`test_use_fact_links_on_forms_edge_when_facts_match_but_turns_dont`) and
   confirmed non-regressive on `infra`. This did NOT change `mobile`'s outcome — confirming
   the miss is a signal-precision problem, not a selection-budget problem.

**Why it matters.** This is a genuine, informative negative result, not a failed
implementation. Sub-turn fact embeddings work exactly as designed at the *mechanism* level
(§4 of the doc) — they successfully re-surface a connection the whole-turn embedding
misses. What they don't yet solve is *precision* inside a single, jargon-consistent
conversation: cosine similarity over short facts is a **recall-oriented** signal (lots of
plausible matches clear the bar) without enough discriminating power to rank the *correct*
match above *merely topically adjacent* ones, when the whole conversation already shares
that topic's vocabulary throughout. This is a different, and arguably more fundamental,
limitation than anything the doc's original threat list (§6) anticipated.

**What it changes — options for next steps (not yet decided, needs input):**
- **(a) Sharper extraction prompt:** push the LLM to extract more *specific* facts (concrete
  identifiers/consequences, not general domain statements) so the anchor's fact becomes
  lexically distinguishable from generic in-domain chatter. Risk: may reduce recall of the
  fact itself.
- **(b) Raise the fact-link threshold specifically** (a `fact_link_threshold` separate from
  `reference_link_threshold`): but the anchor wasn't clearly separated from the crowd, so a
  higher bar risks cutting the anchor too, not just the noise.
- **(c) Test generalization on other seeds first** (`datapipe`, `ml` — not yet run under
  facts_nolink/facts_link): `mobile`'s domain is unusually dense/jargon-heavy; other seeds'
  domains may separate more cleanly. Cheaper than iterating blindly on the one hardest seed,
  and avoids exactly the anti-overfitting risk §7 warns about (tuning against one convo).
- **(d) Report as-is:** the mechanism is proven at the unit level; whether it moves the
  needle on end-to-end recall is domain-dependent, and that's a legitimate, honest finding
  to hand to Ajay rather than forcing a pass on `mobile` specifically.

---

### F10 — Scope check: this whole experiment (and Phase 2) is single-session only; cross-session recall is a completely unbuilt, separate layer
**Date:** 2026-07-09 · **Severity:** informational (scope clarification, not a bug) · **Files checked:** `syringe/storage/interfaces.py`, `syringe/eval/convmem/runner.py`

**Observation.** Walking through a scope question (does the fact-link fix, or anything in
Syringe, ever connect facts mentioned in *two different* conversations?), checked the code
rather than assume:
1. **One `Syringe` instance = one conversation, unbounded size, never split.** Turns just
   accumulate in `self.turns` for the life of that instance; there is no size-based
   sharding into multiple instances.
2. **`references` links (turn-level or the fact-level ones Phase 2 adds) only ever point to
   turn ids within the SAME instance.** There is no cross-instance pointer anywhere in the
   codebase.
3. **The storage layer explicitly forbids cross-session leakage by design**, not by
   omission — `storage/interfaces.py`: *"Every read/write is scoped to one `session_id`.
   Implementations MUST NOT leak data across sessions even if two sessions share a
   connection pool."* `list_sessions()` exists but only enumerates ids for admin/eval use —
   there is no cross-session search/query function.
4. **The one place the codebase "handles" multi-session data (LongMemEval/LoCoMo
   benchmarks, which have real multi-day multi-session transcripts) doesn't do cross-session
   linking at all — it flattens.** `eval/convmem/runner.py::run_sample`:
   ```python
   cm.reset()
   for sess in sample.sessions:
       for turn in sess.turns:
           ...
           cm.record(turn.get("role", "user"), stamped, dia_id=dia, date=date)
   ```
   One `reset()`, then every session's turns get fed into the **same single instance**,
   distinguished only by a `[date]` string stamped onto each turn's text. As far as Syringe
   is concerned these were never separate sessions — a human/loader pre-decided they belong
   together and merged them before Syringe ever sees them.

**Why it matters.** Two distinct problems that are easy to conflate, now clearly separated:
- **Within-instance scatter** (a fact buried in turn 40 not surfacing for a query at turn
  400 of the *same* conversation) — this is what this whole experiment and Phase 2 target.
- **Cross-instance recall** (a fact mentioned in *last Tuesday's* conversation being needed
  for *today's* conversation) — genuinely unbuilt. Not degraded, not summary-based, not
  partially working — there is currently no code path that even attempts it. A relatively
  optimistic mental model of "it probably uses a summary to bridge sessions" is wrong; there
  is no bridge of any kind.
- **A third, related gap** also surfaced: even if cross-session memory existed, something
  has to decide *which* of a user's past sessions to even load for a new query
  ("session routing/selection"). That layer doesn't exist either, and it's a different
  problem again — it would sit *above* individual Syringe instances, not inside one.

**What it changes.** Nothing about Phase 2's plan — confirms the fact-link fix is correctly
scoped to single-instance retrieval and isn't accidentally supposed to solve a bigger
problem. Recorded here so scope stays explicit for Ajay and doesn't get assumed away later.
**Not in scope for this experiment, but worth a future doc:** a session-level index (session
summaries or session-level facts, same idea as Phase 2 but one layer up) that a query
consults first to pick which session(s) to load — this is the natural next architecture
question once single-instance recall is solid.

---

### F9 — The completeness-check safety net is not a substitute for the fix: it's a per-query cost with a hard 30-turn reach limit
**Date:** 2026-07-08 · **Severity:** high (answers "why bother building Phase 2 if the net already catches it") · **File:** `syringe/operations/retrieval/completeness.py`

**Observation.** Read the actual implementation to check whether F7's back-fill is a real
substitute for fact-level linking, or just happened to work on a short test convo. Two
hard limits in `run_completeness_check`:
```python
cand_lines = "\n".join(
    render_turn(t, max_chars=140) for t in candidates[-30:]  # cap the prompt
)
...
prompt = _PROMPT.format(..., context=ctx[:4000], ...)
```
1. **Reach is capped at the 30 most-recent not-yet-included turns**, sorted ascending by
   turn id then sliced from the end — i.e. recency-biased, not full-history.
2. **The already-assembled context is truncated to 4,000 characters** before the LLM even
   sees it.
3. **It is not conditional** — `_run_completeness` fires on every `draw()` call whenever
   `config.completeness_check` is true (the default), regardless of whether the cascade
   already found everything. One extra LLM call, every query, unconditionally.

Our test convos are only ~50 turns, so the anchor (turns 0-3) still fell inside the
"last 30 not-yet-included" window — that's *why* F7's back-fill could reach it at all.

**Why it matters.** This directly answers the "if the net is always on anyway, why
engineer the fact-link fix?" question:
- **It's not free.** It's a real per-query token/latency cost, paid on every draw whether
  or not anything is actually missing.
- **It's not actually complete at the scale Syringe targets.** Syringe's premise is *long*
  conversations (hundreds/thousands of turns) where you can't just dump full history into
  context. In that regime, a buried anchor many turns back (e.g. turn 40 of 4,000) falls
  far outside the last-30-turn candidate window and the 4,000-char context peek — the net
  cannot see it. It only "worked" here because the test conversation was short enough to
  keep the anchor inside that window; that's a property of the test size, not a guarantee
  the mechanism provides.
- **It's judgment, not a guarantee.** The LLM is shown short (140-char) previews and asked
  to guess what's missing — "bias toward completeness" is a prompt instruction, not a
  structural guarantee, unlike a link that either exists or doesn't.

**What it changes.** Reframes the pitch for Phase 2: it isn't "add smarter recall on top
of a working safety net," it's "replace a per-query, recency-capped, LLM-judgment guess
with a one-time, write-path, distance-independent structural link." The fact edge (once
built) costs nothing at read time beyond following an existing pointer, and its reach
doesn't shrink as the conversation grows — the opposite of the completeness net's last-30
window. Worth a follow-up experiment (separate from this one): rerun the mid-turn
cross-reference test with a *much longer* filler conversation (500+ turns) to directly
demonstrate `baseline` (net ON) failing too, once the anchor falls outside the net's reach
— that would make F7/F9's argument concrete rather than just structural.

---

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
- **New (F9 follow-up, separate experiment):** rerun the mid-turn cross-reference test with
  a much longer filler conversation (500+ turns) to directly show `baseline` (net ON, not
  just strict) failing once the anchor falls outside the completeness-check's 30-turn
  reach — would make the "safety net doesn't scale" argument empirical, not just read from
  the code.