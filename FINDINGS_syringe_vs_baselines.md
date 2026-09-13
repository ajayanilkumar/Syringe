# Findings Log — Syringe vs. Baselines (Ajay's capture DB)

**Source data:** `/Users/mitulgarg/Desktop/Mitul/Projects/Syringe/syringe_data/observability.db`
(768 MB, received from Ajay 2026-08-01; runs captured 2026-07-22 → 2026-07-28)
**Purpose:** a running, append-only record of what this capture DB actually contains and
what it does (and does not) support concluding about Syringe vs. the memory baselines.
Each entry states what we observed, *why it matters*, and what it changes.

**How to use:** newest entries go at the **top of §3**. Do not delete entries — supersede
them (`SUPERSEDED BY Fxx`) so the reasoning trail stays intact. The initial batch (F01–F10)
is in narrative order because it was written in one pass; everything after appends on top.

> **Read-only rule.** Open this DB with `file:...?mode=ro`. Opening it with current
> `SQLiteObservabilityStore` triggers the additive `op_id` / `llm_calls` migration and
> **writes to Ajay's 768 MB file**. Copy it first if you need the original bytes preserved.

---

## 1. Headline

On CORAL, **Syringe beats all five memory baselines pairwise on matched questions, every
comparison significant** (McNemar exact, n=1001). The 79 questions where Syringe misses and
a baseline succeeds are **not** a systematic defect — four candidate explanations were
tested and all were refuted. The real headroom is 143 questions that *every* system misses.

The actionable output is therefore **a paper claim plus a feature justification**, not a
bug fix. See F02, F03, F04.

---

## 2. What is in the DB

| Table | Rows |
|---|---|
| sessions | 5,591 |
| eval_runs | 1,255 |
| spans | 140,408 |
| turns / snapshots | 7,380 each |
| draws | 4,000 |
| artifacts | 3,630 |
| `llm_calls` | **absent** (predates prompt capture) |

**Benchmarks with `eval_runs`:** tau2 (1,208 · T1 · telecom), cosql (20 · B1 · native+long),
convmem (27 · B2 · locomo-interleave).
**Baselines present everywhere:** `mem0`, `zep`, `amem`, `langmem`, `llamaindex`, `resum`,
`sliding_window_k3`, `recent_history`, `full_history`.

**Absent / incomplete:** AppWorld (nothing at all), CORAL (297 sessions but **zero**
`eval_runs`), LongMemEval (convmem supports it; only LoCoMo was run), Syringe-on-LoCoMo
(4 sessions exist — one with 199 draws matching `max_qa=199`, i.e. a complete run — but no
ledger rows). `cost_usd` is NULL on all 1,255 rows.

---

## 3. Findings

### F22 — [IN PROGRESS 2026-08-01] LoCoMo re-run to test F21
Old capture is from 2026-07; Syringe has changed since. Re-running a small subset with the
**hypotheses from F19–F21 stated in advance**, so this is a test rather than a fishing trip.

```bash
SYRINGE_OBSERVE=1 SYRINGE_OBSERVABILITY_DB=results/locomo_recheck.db \
./venv/bin/python scripts/run_convmem_local.py \
  --dataset locomo --mode interleave --n-grid 1 6 --max-turns 90 --max-qa 40 \
  --budget 4000 --conditions syringe,mem0,full_history --provider openai --observe --fresh
```
Matches the scored run on mode/max_turns/budget/provider; `max_qa` cut 199→40 for cost.
`mem0` included because it is the condition that actually beats Syringe here (0.552 vs
0.318 substantive). N ∈ {1, 6} gives granularity at both short and long sessions.

**Pre-registered checks:**
1. **Saturation (F21):** does `snapshots.n_clusters` stay ~7–8 at N=6 (~540 turns), or scale?
2. **Budget (F20):** does the 26.6% over-budget / 1.32× overshoot persist? (deterministic,
   needs no API calls to verify)
3. **Why Stage A stops splitting:** now answerable — the new `llm_calls` capture records the
   `stage_a` prompt, so we can read what it was shown at turn ~300 when it chose to join.
   This was invisible in the old capture.

*Results to be appended here.*

### F21 — LoCoMo cluster granularity SATURATES (the concrete defect)
The scored LoCoMo run produced **50.9 turns per cluster** — ~8× coarser than every other
benchmark. Worse, the cluster count is *flat* as the session grows:

| run | turns | clusters | turns/cluster | reasoning model |
|---|---|---|---|---|
| convmem syringe (scored) | 419 | **7** | 59.9 | gpt-5.4-**mini** |
| convmem syringe (scored) | 699 | **8** | 87.4 | gpt-5.4-**mini** |
| SCENARIOS locomo sample0 | 219 | **37** | 5.9 | gpt-5.4-**nano** |
| apiprobe locomo | 60 | 8–10 | 6–7.5 | gpt-5.4-**nano** |
| *(for scale)* CoSQL long / CORAL | — | — | 7.1 / 5.8 | — |

Absolute cluster count **decreasing** as turns go 219 → 419 → 699 cannot be a scale effect.
Stage A stops creating clusters past ~8.

**Causal chain to the LoCoMo loss:** saturated clustering (7 clusters / 419 turns) → routing
to 2.4 clusters pulls ~120 candidate turns → dose of 55 turns / 3185 tokens → 26.6% of draws
over the 4000 budget (F20) → diluted context → worst substantive accuracy, `open_domain`
0.077 vs Mem0 0.385.
**Caveat:** the two configs differ in three ways at once (model mini/nano, embeddings
OpenAI/SentenceTransformer, budget 4000/3000) and n=2. Cause is not isolated — hence F22.

### F20 — LoCoMo violates its context budget on a quarter of draws
| benchmark | budget | over budget | worst |
|---|---|---|---|
| **convmem (LoCoMo)** | 4000 | **57/214 (26.6%)** | **1.32×** (5288 tok) |
| coral | 2000 | 38/1062 (3.6%) | 1.01× |
| cosql long | 3000 | 17/1012 (1.7%) | 1.07× |
| cosql native / tau2 | — | 0 | — |

CORAL/CoSQL overshoot by 1–7% (trim-boundary rounding). LoCoMo overshoots by up to a third,
on a quarter of draws — a real budget-enforcement failure on LoCoMo's shape (many short
turns; median 55 per dose rather than a few long ones).

### F19 — LoCoMo protocol: entity extraction is FINE, resource extraction is absent
LoCoMo (`convmem`) runs on **`ResearchProtocol`** — a *document-retrieval* protocol, same as
CORAL. There is no conversational protocol.

**Refuted:** the obvious "wrong NER for conversation" hypothesis. `ResearchProtocol.
extract_entities` is capitalized-phrase/quoted-title/year regex, yet captured LoCoMo turns
carry `'the kids'`, `'yesterday'`, `'painting of a woman'` — lowercase and relative-temporal,
which that regex cannot produce. **In v4 Stage A's LLM does the NER**, so the protocol's
extractor is bypassed. Entity quality is not the problem.

**Real gap:** `extract_resources` returns `[]` for **100%** of LoCoMo turns (base default).
Its own docstring calls resources *"the signal that lets clustering recognise when a turn
RE-ENTERS a prior working context after an interleaving gap"* — precisely LoCoMo's
interleaved regime — but opts pure-conversation domains out of it. LoCoMo has an unused
candidate handle: the **19 distinct dated session episodes** per conversation.
**Why it matters:** this is the same *class* of bug as the τ² `Tau2Protocol` plain-text
extractor fix (0.193 → 0.2675, 9th → 1st): a protocol not surfacing the domain's actual
state. Proposed feature: a conversational protocol surfacing episode date / speaker-dyad as
resources, giving LoCoMo the resource-continuity mechanism tool domains already get.

### F16 — The paper's four benchmarks are CoSQL / LoCoMo / τ²-bench / CORAL
From `PAPER.md` §5: **B1 CoSQL**, **B2 LoCoMo**, **B3 τ²-bench telecom**, **B4 CORAL**.
**LongMemEval is not one of the four** — the `convmem` harness loads it (`loader.py`), but
the paper benchmark is LoCoMo. AppWorld is likewise not a paper benchmark, so its absence
from the DB is not a gap.
Status in this DB: CoSQL ✅ (no outcomes), LoCoMo ✅ (no Syringe arm), τ² ✅ (truncated),
CORAL ✅ sessions only (no ledger).

### F15 — This DB's CORAL run is NOT the one in PAPER.md §5.3
Paper reports CORAL **native, n=381**: Syringe MRR 0.5538, **3rd of 11**, in a "parity
cluster" (ReSum 0.5628, LlamaIndex 0.5557, Syringe 0.5538, A-Mem 0.5520, Mem0 0.5437).
This DB gives Syringe **recall@10 0.7104 / MRR 0.4579, 1st**, on n=1174 (baselines ~3800),
and **LlamaIndex is effectively absent** (2 sessions). Paper §5.3 also notes the
interleaved (group-size 4) run is *"pending a re-run"*.
**Why it matters:** the F05 McNemar win is on **this** run, which is a different
configuration from the published native numbers — most likely the interleaved one. Session
metadata carries no group-size marker, so it cannot be resolved from the DB.
**Confirm with Ajay which CORAL configuration this is before using F05 in the paper.**

### F14 — τ²-bench is truncated in two independent ways
1. **Run truncation.** `syringe_agent` reached **76/114 tasks (67%)**; all nine baselines
   reached 114/114. The `syringe` condition reached **0/114**. The F13 parity result is
   therefore on the first 75 tasks only; 39 tasks were never run for Syringe.
2. **Payload truncation.** 100% of `agent_exchange.payload_input` hits the 20,000-char cap
   in *every* condition — the telecom policy alone exceeds it, so the conversation is cut
   off and payload length is a constant. Baseline τ² sessions have `turns=0`, so nothing
   else records what the agent saw.
**Why it matters:** (1) makes the τ² comparison provisional; (2) makes per-task diagnosis
and any token-efficiency claim on τ² impossible from this capture.

### F18 — Syringe wins the *interference* regime on all four; it does not win controls
Reading `PAPER.md` §5 against this DB, the same shape appears on every benchmark:

| Benchmark | Control / easy regime | Interference / hard regime |
|---|---|---|
| CoSQL (B1) | **8th** on `native` (0.5568) | **1st** on `long` (0.5056); smallest interference cost −0.051 vs −0.094…−0.153 |
| τ² (B3) | parity on tasks 1–75 (F17) | ~0.243 on tasks 76–114 vs baselines 0.026–0.154 |
| LoCoMo (B2) | **loses**: 4th substantive (0.318) vs Mem0 0.552 | flattest in N (−0.025) vs full_history −0.223, sliding_window −0.376 |
| CORAL (B4) | 3rd in a parity cluster (paper, native n=381) | 1st in this DB's run (F05/F15) |

**Why it matters:** "Syringe only wins CORAL" is wrong, but so is "Syringe wins on
accuracy". The consistent, defensible claim is **degradation resistance under
interference** — it is at or below parity in every control condition and best-or-near-best
in every stressed one. Note LoCoMo is a genuine loss on absolute substantive accuracy
(Mem0 is both flatter *and* better); the paper already says so and should keep saying so.

### F17 — CORRECTS F13: τ² is a win, and the win is in tasks 76–114
The F12 reconstruction **exactly reproduces `PAPER.md` §5.2** for every baseline it lists —
recent_history 0.2544, A-Mem 0.2281, ReSum 0.2281, full_history 0.2193, LangMem 0.1053 —
confirming both the method and that this DB *is* the paper's τ² run.

Tasks **76–114 are far harder for every baseline**:

| condition | tasks 1–75 | tasks 76–114 | delta |
|---|---|---|---|
| mem0 | 0.307 | 0.026 | −0.281 |
| full_history / zep | 0.307 | 0.051 | −0.255 |
| sliding_window_k3 | 0.280 | 0.026 | −0.254 |
| amem / resum | 0.293 | 0.103 | −0.191 |
| llamaindex | 0.240 | 0.051 | −0.189 |
| recent_history | 0.307 | 0.154 | −0.153 |
| **syringe_agent** | **0.280** | **~0.243 (implied)** | **≈ −0.037** |

**F13's "parity" was an artifact of the truncation** (F14): the first 75 tasks are the easy
prefix where everyone scores ~0.28–0.31, so a comparison restricted to them cannot show a
difference. That much is measured.

**The 0.243 is an inference across two different runs — treat it as a hypothesis.**
Timestamps show the baselines ran **07-22→07-23** (and match the paper exactly, so they
*are* the paper's run) while `syringe_agent` ran **07-25** and stopped at 76. The paper's
complete 114-task Syringe run is **not in this DB at all**. Combining the paper's 0.2675
with this DB's 0.280-over-75 therefore mixes runs, and τ² is stochastic.

What survives regardless of run identity: if Syringe collapsed on the tail the way every
baseline does (~0.05), its 114-task average would be ≈ 0.28·(75/114) + 0.05·(39/114) ≈
**0.20**, well below the paper's reported 0.2675 and below recent_history's 0.2544. So the
paper's number *requires* Syringe to hold up on the tail — the direction is sound, the
0.243 point estimate is not measured.
**Action:** get Ajay's complete τ² capture and verify per-task rather than by arithmetic.
Also note the paper's 0.2675 is **conditional on the `Tau2Protocol` plain-text extractor
fix** (0.193 → 0.2675, 9th → 1st).

### F13 — [SUPERSEDED BY F17] τ²-bench parity on the truncated prefix
Per-task outcomes were reconstructed (F12). On the 75 matched tasks, Syringe **28.0%**:

| baseline | pass@1 | S✓B✗ | S✗B✓ | p |
|---|---|---|---|---|
| full_history / mem0 / recent_history / zep | 30.7% | 9–13 | 11–15 | 0.82–0.85 |
| amem / resum | 29.3% | 10–11 | 11–12 | 1.00 |
| sliding_window_k3 | 28.0% | 11 | 11 | 1.00 |
| llamaindex | 24.0% | 11 | 8 | 0.65 |
| langmem | 14.7% | 17 | 7 | 0.06 |

**Six of nine match or beat Syringe; no comparison is significant.**
**The 44-task "fix list" is not actionable:** with Syringe failing 54 and each baseline
passing ~30%, chance alone predicts ~52 tasks where ≥1 of 9 baselines passes. Observing 44
is *below* chance, and the discordant counts are symmetric (11v12, 13v15, 11v13). Only 10
tasks were failed by every system.

### F12 — τ² per-task outcomes ARE recoverable from cumulative checkpoints (method)
Supersedes the "tau2 is unjoinable" half of **F02**. `pass@1 × n` is always integral, so
consecutive checkpoint deltas give each task's binary outcome. After segmenting restarts
(n decreasing ⇒ new run) and taking the longest run per condition, all conditions
reconstruct **contiguously**: 114 tasks per baseline, 75 for `syringe_agent`.
**Index alignment validated:** all 36 baseline pairs agree above chance (mean lift
**+0.075**), consistent with task index meaning the same task across conditions. The lift
is modest, so τ² outcomes are noisy — treat small discordant counts as noise.

### F11 — CoSQL: Syringe is 2nd of 11 on tokens, but there is no accuracy to pair with it
Matched on the 20 databases `syringe[native]` covers (`prompt_tokens` on 16,766 spans):

| condition | mean prompt tokens |
|---|---|
| sliding_window_k3 | 680 |
| **syringe[native]** | **711** |
| amem 753 · zep 787 · mem0 879 · resum 959 | |
| langmem 1035 · llamaindex 1051 · recent_history 1074 · full_history 1102 | |
| **syringe[long]** | **1725** ⚠️ |

Syringe[native] is **−23% vs the baseline mean (924)**. But CoSQL `eval_runs` have
`metrics.n=0` — **no exec accuracy recorded** — so this is cost without correctness.
`syringe[long]` is **2.4× syringe[native]** and the most expensive condition measured;
baseline session labels carry no native/long marker, so only the Syringe-internal
native-vs-long ratio is a like-for-like comparison.

### F10 — `resolved_query` is captured; the router's *prompt* is not
`cluster_router` spans carry `resolved_query` (3,998 spans overall, 1,117 in CORAL; 77 of
the 79 fix-list questions covered). Join path: within a session, `draw.query` → the next
`cluster_router.resolved_query`, ordered by `start_ts`.
**Why it matters:** we can see what the router *produced* but not what it *read* (which
cluster summaries). That is exactly the gap the new `llm_calls` capture closes, so the
ingest-shaping vs. retrieval-ceiling question (F04) is unanswerable on this DB but
answerable on any new run.

### F09 — Two analysis bugs that silently inverted results (methodology)
1. **A miss is `rank: None`, not `-1`.** An `int(rank)` cast threw and `continue`d, silently
   dropping every miss and reporting a fix list of **0**.
2. **Absent ≠ miss.** `rows[q].get('syringe') is None` counted questions Syringe never ran
   as misses, inflating "syringe misses" from 222 to 2,958.
**Why it matters:** both produced plausible-looking output. Any future triage over this
schema must treat `None` as miss and test key-presence separately.

### F08 — Rank-depth truncation refuted
Syringe reaches `max_rank=20`, same as every baseline, and its share of found-golds at
rank ≥ 6 is **20.7%** vs baselines 20.6–21.3%. Syringe is not returning a shorter
candidate list; its rank *shape* is indistinguishable from baselines.

### F07 — Resolver quality refuted as the failure cause
Across the fix list vs. the rest: deixis in the question **65.8% vs 65.0%**; deixis still
present *after* resolution **28.6% vs 33.1%**; query expanded by the resolver **90.9% vs
83.1%**; multi-passage gold **38.0% vs 47.4%**.
The fix list is *cleaner and more expanded* than the questions Syringe gets right.
Trace example: *"Can you share more about his early life and education?"* → resolved to
*"Brian Davies's early life and education"* — correct resolution, still missed.
**Why it matters:** an eyeball scan of the fix list shows pronouns everywhere and invites
a "fix the resolver" conclusion. The whole dataset is 65% anaphoric; that pattern is
confirmation bias. **Do not propose a resolver fix from this data.**

### F06 — Syringe's misses are shared-hard, not Syringe-specific
Of Syringe's 222 genuine misses (ran + missed) in the shared set:

| Baseline | hit on Syringe's misses | its overall rate |
|---|---|---|
| amem | 19.8% | 74.8% |
| mem0 | 18.0% | 74.0% |
| langmem | 16.2% | 72.6% |
| resum | 17.1% | 71.1% |
| zep | 13.5% | 61.2% |

Union of all five recovers only **35.6%**. **143 of 222 are missed by every system.**
Fix-list questions also have a best-baseline rank of mean 7.14 / median 6, vs 2.45 / 1 for
the rest — the winning baseline barely scrapes these in.

### F05 — Syringe wins every pairwise comparison on CORAL (the headline)
McNemar exact, gold-found yes/no, matched questions (n=1001), Syringe recall **77.8%**:

| Baseline | Baseline recall | S✓B✗ | S✗B✓ | p |
|---|---|---|---|---|
| amem | 74.8% | 74 | 44 | 7.3e-03 ** |
| mem0 | 74.0% | 78 | 40 | 6.0e-04 *** |
| langmem | 72.6% | 88 | 36 | 3.4e-06 *** |
| resum | 71.1% | 105 | 38 | 1.9e-08 *** |
| zep | 61.2% | 196 | 30 | 4.6e-31 *** |

Unmatched recall over all attempted questions: syringe 0.779 (n=1174), amem 0.699,
langmem 0.699, mem0 0.689, resum 0.688, zep 0.515.
**Caveats:** single run, no seeds, no variance estimate; 1,001 of 3,737 questions (Syringe
ran ~1,174 vs baselines ~3,800). `full_history` (n=4), `gold_rewrite`/`raw` (n=53) are too
small to include.

### F04 — The discordant set: 79 questions, no distinguishing feature
Across 1,001 shared questions: **79** Syringe-missed / ≥1-baseline-found (6 of them found
by all five); **13** Syringe-found / all-baselines-missed; **155** both found but Syringe
≥2 ranks worse. F07 and F08 refute every structural explanation tested.
**Why it matters:** this is the union of the discordant cells of a comparison Syringe wins
(F05). Treating it as a defect list misreads the direction of the result.

### F03 — CORAL is the only benchmark that supports a per-item head-to-head
`agent_exchange` spans in CORAL sessions carry `question` + `gold` + `rank` + `condition`
(20,602 spans) — a genuine per-question join key across Syringe and baselines.

### F02 — tau2 and CoSQL cannot support the comparison as captured
- **tau2:** `params.tasks` is a *count*, not an id; the 1,208 rows are **cumulative
  checkpoints** (n grows 1,2,3…), so averaging across rows is meaningless. No task id on
  any span. `syringe_agent` completed **76 tasks vs 114** for every baseline — different
  subsets, so even the aggregate is not comparable. At the final checkpoint syringe_agent
  leads (pass@1 0.276 vs recent_history 0.254) but this is **not** a like-for-like number.
- **tau2 payloads are unusable:** **100%** of `agent_exchange` `payload_input` values hit
  the 20,000-char cap — the telecom policy alone exceeds it, so the conversation is cut
  off. Baseline tau2 sessions have `turns=0`, so that payload was the only record.
- **CoSQL:** has the keys (`dialogue_id` + `condition`, 319 dialogues × 10 conditions
  including `syringe`) but **no outcomes** — all 20 `eval_runs` have `metrics.n=0`.

### F01 — Session capture ≠ the eval_runs ledger
CORAL has 297 captured sessions and zero ledger rows; convmem has a complete-looking
Syringe session (199 draws vs `max_qa=199`) and zero Syringe ledger rows. The traces exist;
the scored numbers were never written.
**Why it matters:** the paper table reads the ledger, so these runs are invisible to it even
though the expensive work was already paid for. Possibly scoreable offline from the captured
draws without re-running.

---

## 4. What this justifies

**Justified**
- **A headline CORAL result** — Syringe > 5 baselines pairwise, McNemar-significant,
  currently unclaimed and sitting in Ajay's DB.
- **A retrieval-ceiling feature** aimed at the 143 all-systems misses (multi-hop retrieval,
  lexical/BM25 recall, query decomposition). Framing: *"Syringe already dominates the
  resolvable set; the remaining headroom is questions no memory system retrieves."*

**Not justified by this data**
- Any resolver fix (F07). Any rank-depth/top-k change (F08).

---

## 5. Next steps

- [ ] Pull the 143 all-systems-miss questions; check whether their gold passages were ever
      ingested into a reachable cluster (ingest-shaping vs. retrieval-ceiling).
- [ ] Re-run Syringe on the full 3,737 CORAL questions to lift the comparison off the
      1,001-question subset; add seeds for a variance estimate.
- [ ] Score the existing convmem/CORAL Syringe sessions offline into `eval_runs` (F01).
- [ ] Record `task_id` in tau2/CoSQL `eval_runs.params` + session metadata — one line per
      harness, makes tau2 joinable (F02).
- [ ] Raise `SYRINGE_PROMPT_MAX_CHARS` or store the static tau2 policy once, so tau2
      payloads stop being 100% boilerplate (F02).

---

## 6. Reproduction

All analysis was ad-hoc Python over the DB, read-only:

```python
import sqlite3
db = "/Users/mitulgarg/Desktop/Mitul/Projects/Syringe/syringe_data/observability.db"
c = sqlite3.connect(f"file:{db}?mode=ro", uri=True)   # read-only: do NOT migrate Ajay's file
```

The per-question matrix that everything above derives from:

```python
# question -> condition -> best rank (None = miss). CORAL only.
rows = {}                      # spans where fields LIKE '%"gold"%' in sessions labelled coral
# fields: question, gold, rank (None = miss), condition
```

To browse it in the UI (**this migrates the file — copy first**):

```bash
cp .../syringe_data/observability.db /tmp/ajay_copy.db
./venv/bin/python -m syringe.observability.server --db /tmp/ajay_copy.db
```
