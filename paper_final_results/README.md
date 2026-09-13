# Final reported results

Everything the paper reports, and nothing else. Run `python score_all.py` to
regenerate every number from the raw records in this folder; it writes
`RESULTS.json`.

All metrics are recomputed from **per-unit records** (`per_qa`, `details`,
`simulations`), never read from a stored aggregate, so a runner-side
aggregation bug cannot reach the paper.

## What is here

| folder | benchmark | Syringe run | baselines |
|---|---|---|---|
| `tau2/` | tau2-bench telecom, 114 tasks | **v3** | 9, from the earlier campaign |
| `cosql_long/` | CoSQL-Long, 26 dialogues | **v3** | 9, from the earlier campaign |
| `locomo_n1/` | LoCoMo N=1 interleaved, 199 QA | **v3** | 9, from the earlier campaign |
| `coral_g1/` | CORAL G1, 381 scored draws | **v1** | 10, same file |

`syringe_v3.*` is ours; `baseline_*.json` are the comparison conditions. The
old v1 Syringe results were excluded everywhere except CORAL, where v1 *is*
what we report.

## Headline numbers

| benchmark | metric | Syringe | best baseline | rank |
|---|---|---|---|---|
| CoSQL-Long | exec. accuracy | **0.5522** | 0.4688 (full_history) | **1st** |
| LoCoMo N=1 | f1 | **0.4708** | 0.4359 (mem0) | **1st** |
| LoCoMo N=1 | judge | 0.5452 | 0.5528 (mem0, sliding_window) | 2nd |
| CORAL G1 | r@5 | **0.6406** | 0.6373 (llamaindex) | **1st** |
| CORAL G1 | r@1 | 0.2635 | 0.2690 (resum) | 2nd |
| CORAL G1 | MRR | 0.5538 | 0.5628 (resum) | 2nd |
| tau2 telecom | strict pass@1 | 0.2368 | 0.2544 (recent_history) | 2nd |

## Metric definitions, and three caveats that matter

**tau2 — strict pass@1.** The product of the `reward_breakdown` components, not
tau2's top-level `reward` field (which credits escalation to a human agent as
success). On telecom the two agree exactly.

> **Do not report avg reward as a second column.** It is *identical* to pass@1
> for every condition, because telecom's reward basis is `ENV_ASSERTION` and
> env assertions are pass/fail predicates — averaging binary outcomes is the
> pass rate by definition. Verified across all 1,140 baseline simulations:
> every reward is exactly 0.0 or 1.0.

Three baseline simulations (2 `recent_history`, 1 `langmem`) carry no
`reward_breakdown`. They are counted as **failures**, keeping every condition
on n=114. Dropping them would shrink those denominators and flatter those two
baselines against the rest.

**CoSQL-Long — execution accuracy**, averaged over the 26 dialogues.

**LoCoMo N=1 — f1 and judge**, recomputed from `per_qa`. Note `score.py`'s rule
for the *adversarial* category: f1 is 1.0 when the prediction correctly declines
to answer, 0.0 otherwise — there is no token overlap to compute against a gold
of "not answerable".

> **recall@k is not comparable across conditions and is reported for Syringe
> only.** `full_history` and `sliding_window` feed all 419 turns, so they score
> a trivial 1.0; `mem0`, `zep`, and `resum` are not turn-indexed and score 0.0.
> Only Syringe (mean 2.7 retrieved ids) and amem (15.0) retrieve a real ranked
> subset. `score_all.py` prints `-` for the rest rather than let the column be
> read as a result.

**CORAL G1 — r@1, r@5, MRR.** Fractional recall: of a draw's gold ids, the
fraction appearing in the top-k. **r@10 and r@20 are deliberately not
reported** — `details` stores `top10` only, so r@20 is unmeasurable and
identical to r@10 by construction.

## Honest reading of the CORAL result

Syringe leads r@5 by **0.0033** over llamaindex — on n=381 that is about 1.3
draws. It is 2nd on r@1 (resum leads) and 2nd on MRR (resum leads). The r@5
lead is real but within noise, and the ranking is not stable across cutoffs.
Presenting r@5 as a decisive win while omitting r@1 and MRR would not survive
review; all three are reported together for that reason.
