# AAAI 2027 — Final Execution Scope (evals, costs, API-vs-Colab)

**Written 2026-07-12. Deadline Jul 28. Hard budget: $250 API (out of pocket) +
208 Google Colab Pro compute units. No Gemini/OpenAI credits remain.**

> **2026-07-20 STATUS UPDATE (supersedes budget + wiring rows below):**
> - **OpenAI balance: ~$4 remaining.** The §4 allocation table is no longer
>   executable as written. Zero-OpenAI-cost paths now carry the load: the
>   **gemma HuggingFace provider (E2B only)** is approved for smoke/dev runs,
>   and Colab (208 units, §5) remains the scale backbone. Remaining OpenAI
>   dollars are reserved for single targeted reruns only — nothing speculative.
> - **Full smoke matrix passed (Jul 20):** every benchmark × every wired
>   baseline ran on OpenAI end to end — CoSQL native+Long 8/8 conds, tau2 2/2,
>   tau-bench 7/7, AppWorld 2/2, CORAL 6/6, LoCoMo 9/9. CORAL's 2-session smoke
>   reproduces the headline interference ordering (syringe r@10 .491 >
>   gold_rewrite .468 > raw .336 ≫ full .121 / recent .088).
> - **Baseline connectors hardened (all committed):** LangMem OpenAI-shape
>   tool_calls fix; Mem0 tool-role mapping (tool results now visible to its
>   fact extractor) + fastembed for its BM25 hybrid; A-Mem
>   max_tokens→max_completion_tokens shim; **Zep/Graphiti gained an OpenAI
>   provider** (OpenAIClient/Embedder/Reranker, reasoning effort pinned) —
>   §6b's "Gemini-named defaults" caveats are resolved.
> - **Harness knobs that the paid runs MUST use:** tau2 `--recent-budget`
>   (default 1500; the old 0.7×budget window swallowed whole conversations →
>   empty doses) and CoSQL `--completeness-ratio` (default 0.15; 0.5 let the
>   completeness pass re-add everything rerank trimmed).
> - **Observability upgrades for the reviewer artifact:** per-call
>   `agent_exchange` spans (full composed prompt in / model output out, 20k
>   payload caps) on every benchmark agent; fixed tracer takeover so spans
>   attribute to the correct session; baselines scoped to no-tracer.
> - **Open flags:** zep scores 0 on LoCoMo despite a working pipeline
>   (extraction quality vs. our wrapper — probe on gemma before spending API);
>   mem0 recall@k semantics (no turn identity → excluded vs. zero, decide for
>   T2/T3); LongMemEval pipeline validated end to end (loader/ingest/draw/judge)
>   but unscored — still cut for the paper per §9 unless a gemma/Colab run is
>   free.
> - **T5 ablation audit (Jul 20): `rerank=True` row was a no-op.** Both
>   `run_cosql.py` and `run_convmem_local.py` hardcoded `rerank=True` into the
>   syringe condition's base config, so `SYRINGE_ABLATION='{"rerank":true}'`
>   (§1's "LLM trim vs deterministic" row) set a value that was already true —
>   the ablation result would have been byte-identical to the un-ablated
>   `syringe` row, silently. Fixed: both runners now default `rerank=False`
>   (deterministic budget-trim, matching every other benchmark's runner); the
>   T5 row now produces a real behavioral difference (verified offline). This
>   also changes the syringe condition's DEFAULT behavior on CoSQL/CoSQL-Long/
>   convmem going forward — intentional, confirmed with the user, not a
>   silent side effect. The other 7 T5 flags were audited the same way
>   (apply_env_ablation exercised + a live offline behavioral check on
>   enforce_budget) and are genuinely wired; no other no-ops found.

Companion assets: `notebooks/aaai_evals/` (one runner notebook per table, each
with a COST GATE header) and the `eval_runs` ledger (`/api/runs` +
`results/aaai_runs.jsonl`) — every final number is logged with params, models,
git commit, and links to its captured observability sessions. That ledger + the
session DB export is the reviewer transparency artifact.

---

## 1. The paper's tables and figures (locked list)

| asset | content | conditions | regime | backbone |
|---|---|---|---|---|
| **T1** Main tool results | AppWorld TGC/SGC (Test-N), tau2 pass@1 (telecom+retail[+airline]) | full_history, syringe [, recent] | **native** | API |
| **T2** CoSQL | native exec-acc + CoSQL-Long overall/callback acc + recall@k | full_history, sliding_window, syringe | native + **interleaved** | API |
| **F2** Distance figure | callback accuracy vs reference distance d∈{≤5,6–10,11–20,>20} | same runs as T2 (no extra spend) | interleaved | API |
| **T3** Accumulation | judge/F1/recall@k + tokens vs N∈{1,3,6}, LoCoMo interleave | syringe, full, recent, mem0, langmem, resum | **interleaved** | **Colab** |
| **F3** Token divergence | avg tokens vs N per condition (from T3 logs) | — | — | derived |
| **T4** CORAL | recall@{5,10,20}/MRR, query-forming conditions, 20 interleaved sessions | raw, recent, full, gold_rewrite, syringe, syringe_no_entities | **interleaved** | API (free conds $0) |
| **T5** Ablations | 8 flag rows on CoSQL-Long(10) + convmem N=3(20QA) | syringe[flag] | interleaved | API |
| **T6** Efficiency | tokens/turn, LLM calls/turn, $/task vs baselines | — | — | derived ($0) |
| **F1** Fidelity probe | exact-value recall / fabrication rate after long sessions | full, sliding, syringe | interleaved | API (small) |
| **T7** Backbone check | T2-subset + T3 headline rows on Qwen3.5-14B | syringe vs full | both | **Colab** |

Ablation rows (T5): `enforce_budget=False` (always-inject — mirrors Meta's
selectivity ablation), `rerank=True` (LLM trim vs deterministic), `completeness_check=False`,
`use_clustering=False`, `use_artifacts=False`, `always_include_recent_k=0`,
`use_reference_links=False`, `extract_facts_llm+use_fact_links=True` (PR #1, positive arm).
CORAL no-entities is already run (T4).

## 2. Interleaving design — the explicit answer

**Dual-regime reporting, stated openly in §5.1 of the paper:**

- **Native regime** (external validity, no modification): AppWorld Test-N,
  tau2 base split, CoSQL native, LoCoMo N=1. Expected story: *parity with
  full-context at a fraction of the tokens* (memory rarely load-bearing here —
  say so; the budget sweep in T6 shows syringe enables small-budget operation).
- **Interference regime** (the thesis): CoSQL-Long (interleaved dialogues +
  non-leaking callbacks), convmem accumulation (INTERLEAVE mode, N=3/6),
  CORAL (4-way woven conversations). Expected story: *only non-collapsing
  system; naive context injection is worse than no context* (CORAL spike:
  full_history r@10 0.108 vs raw 0.344 vs syringe 0.568).

Same architecture and config across both regimes — no per-regime tuning. This
preempts "you only win on your own synthetic stress test": we show native
parity first, then the controlled failure of every baseline under interference.

## 3. Measured cost anchors (2026-07-12, gpt-5.4-mini agent / nano cascade)

| anchor | measured |
|---|---|
| tau2 task (agent+user sim, telecom, ~30 steps) | **$0.062/task/condition** |
| CORAL syringe arm | **~$0.50/session** (~35 ingests + ~20 draws) |
| AppWorld task (syringe, 7 steps, budget 800) | ~$0.05–0.10 (est. from token counts) |
| CoSQL native dialogue (3 turns, syringe) | ~$0.05–0.10 (est.) |
| convmem diagnostic sweep (MAX_QA≈20, N-grid, per condition) | ~$2–6 (June, flash-class) |
| Syringe overhead | ~2 light calls/ingest + ~3/draw (post budget-as-precision) |

> Prices for gpt-5.4-mini/nano not re-verified against the current OpenAI page.
> **Rule: after each notebook's smoke run, check the dashboard's measured cost
> against the estimate here; if >1.5× over, STOP and re-scope.**

## 4. API budget allocation ($250 total; plan to $187, reserve $63)

| item | sizing | est. $ |
|---|---|---|
| T1 AppWorld | 168 tasks × {full, syringe} + 50-task recent arm | 40 |
| T1 tau2 | telecom 114 + retail 114 × {llm_agent, syringe_agent} (airline if reserve allows) | 38 |
| T2 CoSQL native | 50 dialogues × 3 conds | 8 |
| T2 CoSQL-Long (+F2) | 15 sessions × 3 conds | 35 |
| T4 CORAL paid arms | 20 sessions × {syringe, no_entities} (free conds $0) | 20 |
| T5 ablations | 8 rows × (10 Long sessions + 20-QA convmem N3) | 25 |
| F1 fidelity probe | 10 sessions × 5 probes × 3 conds | 6 |
| smokes + reruns + judge-validation | — | 15 |
| **planned total** | | **≈187** |
| **reserve** (failed runs, airline domain, 3rd seed anywhere) | | **63** |

Seeds: T2-Long and T3 headline rows get 3 seeds (T3 seeds are Colab, free-ish);
everything else 1 seed with per-item n reported. Batch API is NOT worth wiring
for this size (agentic rollouts are sequential; the −50% applies to too little).

## 5. Colab plan (208 units)

Unit math (Colab Pro approx): A100-40GB ≈ 11.8 u/hr, L4 ≈ 2.4 u/hr →
208 u ≈ **17 A100-hours** or **~85 L4-hours**. Strategy: L4 + AWQ-quantized
**Qwen3.5-14B-Instruct** served by vLLM with an OpenAI-compatible endpoint —
both our provider registry (`SYRINGE_LLM_PROVIDER=openai` + `OPENAI_BASE_URL`)
and litellm can point at it unchanged.

| job | est. units |
|---|---|
| T3 accumulation, full table (6 conds × N∈{1,3,6} × 40 QA), 3 seeds | 75–120 (L4, ~10–16 hr/seed) |
| T7 backbone check (T2 subset 10 sessions × 2 conds + T3 syringe/full rows) | 30–45 |
| judge validation (Qwen-judge vs nano-judge agreement on 50 QA) | 2 (+$1 API) |
| slack / retries | ~40 |

Judge policy: T3 judged by the **same judge for all conditions**. Preference:
nano API judge (cheap, ~$3 across T3) for consistency with T1/T2 — Colab only
answers; judge stays API. If even that must move, validate Qwen-judge agreement
≥90% on 50 items first.

**Colab risks:** session time limits (checkpointed harness already resumes),
L4 throughput on the cascade's structured calls (vLLM guided decoding —
budget 2× the estimate), quant quality on Stage-A discrimination (run the
40-turn LoCoMo clustering sanity check from EXPERIMENTS 2026-06-28 before the
full sweep; if clusters collapse on AWQ, escalate to A100 fp16 and halve scope).

## 6. What requires API (non-negotiable) vs Colab-able

- **API required:** T1 (tool-calling reliability of agent + tau2 user sim — an
  open 14B collapses task success and the deltas drown in failure noise),
  T2 agent (SQL gen quality), T5 (must share T2's backbone for comparability),
  T4 paid arms (nano/mini already cheapest), F1 (tiny).
- **Colab:** T3 entirely (QA answering + syringe cascade; judge stays API),
  T7 by definition, any exploratory reruns.
- **$0:** T4 free conditions (BM25 only), T6/F3 (derived from ledger + session DB),
  all offline/stub verification.

## 6b. Baseline coverage matrix — use everything we built

All framework baselines live in `syringe/eval/memory_baselines.py` and have
per-benchmark adapters where marked ✅. Rule: **every table includes every
baseline that has a working adapter for that harness** — a missing baseline is
a reviewer question we don't need.

| baseline | philosophy | convmem (T3) | CoSQL (T2/T5) | tau/tau2 + AppWorld (T1) | CORAL (T4) |
|---|---|---|---|---|---|
| full_history | oracle ceiling | ✅ run | ✅ run | ✅ run | ✅ run |
| recent/sliding window | truncation | ✅ run | ✅ run | ✅ run (tau) | ✅ run |
| ReSum | summarize + reset | ✅ run | ✅ run | ✅ run (tau v1) | ✅ wired (FrameworkQuery) |
| LangMem | reflection/summary | ✅ run | ✅ run | ✅ run (tau v1; tool_calls fix) | ✅ wired (FrameworkQuery) |
| LlamaIndex Memory | block memory | ✅ run | ✅ run | ✅ run (tau v1) | ✅ wired (FrameworkQuery) |
| Mem0 | fact store + retrieve | ✅ run | ✅ run (OpenAI cfg verified) | ✅ run (tau v1; tool-role fix) | ✅ wired (FrameworkQuery) |
| Zep/Graphiti | temporal KG | ✅ run (OpenAI provider added; scores 0 — quality probe pending) | — | — | ✅ wired (FrameworkQuery) |
| A-Mem | link-based memory | ✅ run (max_tokens shim; evolution now live) | — | — | ✅ wired (FrameworkQuery) |
| gold_rewrite | human upper bound | — | — | — | ✅ run |

**Jul 20 addition — CORAL framework arms (`FrameworkQuery`,
`syringe/eval/coral/runner.py`):** every framework baseline is now a CORAL
query-former via a shared memory-informed resolution step (framework
retrieves; a resolver LLM rewrites the question standalone from that
context — the same power Syringe's router has natively). Wired in
run_coral.py as conditions mem0/langmem/llamaindex/zep/amem/resum;
offline-tested, NOT yet live-run (framework internal LLM calls + resolver ≈
syringe-arm cost per session per framework → run on Colab endpoint or with
explicit sign-off; T4's locked headline row stays the query-forming set,
framework arms are an appendix/camera-ready table).

T2 gains 5 conditions for free (adapters existed, now wired into
`run_cosql.py`: recent_history, resum, langmem, llamaindex, mem0 — with
loud-skip probes if a framework is missing). T3 runs the full 8-condition set
(add zep + A-Mem to the 6 already run; both convmem-adapted). T1 stays
full/recent/syringe — the framework baselines are conversation-memory systems
without tool-calling adapters, and building those now would be new
(confound-prone) engineering, not comparison. Cost impact: T2 grows ~$12
(native 50×2 extra conds ~$5 + Long 15×2 heavier conds ~$7); T3 is Colab.

## 6c. OpenAI Batch API (−50%) — what actually batches

Batchable = independent requests. Our agentic rollouts (CoSQL/AppWorld/tau2
turn t+1 depends on t's executed result) and Syringe's cascade (state-dependent
ingest/draw) are NOT batchable. What is:

| pass | est. standard $ | batched $ |
|---|---|---|
| T3 judge (nano, ~2,900 judgments incl. baselines ×3 seeds) | ~3 | **~1.5** |
| T5 convmem-arm judging | ~2 | **~1** |
| F1 fidelity probes + judging (independent QA over fixed contexts) | ~6 | **~3** |
| A-Mem/mem0-style enrichment passes if rerun | ~2 | **~1** |
| **savings** | | **~$6–8 total** |

Helper: `syringe/llm/openai_batch.py` (`OpenAIBatchRunner.run(prompts)` —
submit/poll/collect, offline-tested). Verdict: worth using for the judge and
probe passes since the helper is already built, but it moves single-digit
dollars — the big levers remain Colab offload (T3) and scope discipline. Do
NOT restructure any agentic run to chase the discount.

## 7. One-time code TODOs before the paid runs (all cheap, all offline)

1. ~~`SYRINGE_ABLATION` env hook~~ **DONE** (config.apply_env_ablation, wired
   into run_cosql/appworld/taubench/tau2/coral; unknown keys raise).
2. F2 distance bucketing in T2 notebook (callback source-turn distance is
   already in longify's metadata).
3. F1 probe generator (gold values come from captured Tier-3 `raw_content` —
   already stored by the observability layer).
4. ~~`run_convmem` provider plumb-through~~ **DONE for --provider openai**
   (Jul 20 all-9-condition LoCoMo run); `OPENAI_BASE_URL` (Colab endpoint)
   still needs one stub-call verification.
5. ~~Wire `log_eval_run(...)` into script tails~~ **DONE** for
   run_appworld/run_tau2 (CORAL notebook logs from result JSON; run_cosql's
   checkpointed summary is printed by the runner — log from the T2 notebook).
6. ~~OpenAI Batch helper~~ **DONE** (`syringe/llm/openai_batch.py`, §6c).
7. ~~Extra CoSQL baselines~~ **DONE** (§6b; mem0/llamaindex OpenAI model
   config verified in the Jul 20 smokes).
8. ~~convmem + taubench runner condition wiring~~ **DONE** (Jul 20: all 9
   convmem conds and all 7 taubench conds exposed via CLI).

## 8. Execution order (Jul 13 → freeze Jul 22)

| dates | work | gate |
|---|---|---|
| 13 | one-time TODOs (§7) + all notebook smokes (~$8) | measured cost ≤1.5× estimates |
| 13–14 | Colab bring-up: vLLM+Qwen, clustering sanity, judge validation | clusters don't collapse on AWQ |
| 14–17 | T3 on Colab (3 seeds) ‖ T2 native+Long on API | T2-Long syringe ≥ sliding-window |
| 16–18 | T1 AppWorld + tau2 on API | smoke pass@1 sane vs Meta-paper reference points |
| 18–20 | T5 ablations + F1 probe + T4 scale | budget ≤ $187 cumulative |
| 20–21 | T6/F2/F3 derivations, all figures, ledger export for supplementary | every table cell has a ledger row |
| **22** | **numbers freeze** — writing only after this point | — |

## 9. Honest scope cuts already decided

- LongMemEval full run: **cut** (LoCoMo carries the conversational axis;
  LME cited + loader kept for camera-ready). *Jul 20: loader/pipeline now
  smoke-validated end to end; a full LME table stays out of scope unless a
  gemma/Colab run is effectively free.*
- ToolTurnBench: **cut** (CoSQL-Long + CORAL interleave protocol released
  as the benchmark artifact instead).
- A-Mem/Zep as live baselines: convmem-only if reserve allows, else cited.
- tau2 airline domain: reserve-contingent.
- 3 seeds everywhere: no — 3 seeds only where the figure's shape is the claim
  (T2-Long, T3).
