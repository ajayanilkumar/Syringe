---
name: coral-triage
description: Triage a captured Syringe recall run (CORAL / AppWorld / LongMemEval) to classify which gold draws missed and route each miss to the right fix site — resolver (query rewrite), config (budget/threshold), or adapter (ingest shaping). Use after an --observe run produces a results JSON + observability.db, when recall looks low or a dataset "doesn't feel fit". Wraps scripts/triage_draws.py with the judgment the deterministic helper can't do.
origin: project
---

# CORAL / recall-run draw triage

Turn "half the gold turns missed" into "N resolver, M retriever-ceiling, K fit bugs"
so you know where **not** to spend time. The expensive generation already ran and is
banked in `results/*.json` + `.syringe/observability.db`; triage only reads it — **no
API, no re-run.**

## When to use

- After a captured `--observe` recall run (`results/coral_smoke.json` or similar) when
  recall is lower than expected, or you suspect a dataset isn't shaped right for Syringe.
- Before touching any adapter/config/resolver code — triage tells you *which* of the
  three it is, and whether a fix is even owed.

Do **not** reach for this to re-run evals or judge answer quality with an LLM — it is a
read-only structural triage of already-captured draws.

## Step 1 — run the deterministic reducer

```bash
python scripts/triage_draws.py results/coral_smoke.json --db .syringe/observability.db
```

- `--condition syringe` (default) picks which arm's draws to triage.
- `--db` joins each miss to its captured `resolved_query` / `query_entities` / `dose_text`
  (join key = the runner's `resolved + " " + entities` retrieval query). Omit it and you
  still get the classification, just without dose inspection.
- `--near N` reports hits that surfaced only below rank N (rerank/threshold candidates).

The helper emits: recall/mrr header, a per-miss classification table (`resolver` vs
`retriever-ceiling` + dose token count), and the resolved_query + dose head for each
resolver candidate. Tee it to a file (`| tee results/<run>_triage.txt`) if you want it
in the editor.

## Step 2 — apply judgment the helper can't (this is the point of the skill)

The helper's `resolver` flag is a **deixis heuristic** and over-flags. Reclassify by hand:

- **Named-entity possessive is a FALSE POSITIVE.** If the resolved query already names
  the entity — *"What has Dario Argento done throughout **his** career?"* — the "his"/"that"
  is grammatical, not an unresolved reference. Treat it as **retriever-ceiling**, not a
  resolver bug. A genuine resolver miss looks like *"what about **the second one**?"* with
  **no** entity named.
- **Confirm gold-absence vs junk-dose.** Open the draw in the portal (`dose_text`). If the
  dose is dominated by a greeting / a repeated turn / boilerplate → that's an **adapter**
  problem (the tau2 junk-turn-0 class), regardless of what the classifier said.

## Step 3 — route to the fix site

| Symptom (after Step 2) | Fix site | Where |
|---|---|---|
| Resolved query still carries an **unresolved** reference (no entity named) | **resolver** | query-rewrite stage in `syringe/core/graph.py` draw path |
| Dose dominated by greeting / duplicate / boilerplate turn | **adapter** | the benchmark's ingest site (`syringe/eval/<bench>/…` `record()` / `inject_messages`) — add a guard like the tau fix |
| Dose starved or overflowing with junk at the budget | **config** | `context_budget`, `cluster_threshold` |
| Clean, entity-named query but BM25 still missed the gold passage | **none** | lexical retriever ceiling — not a Syringe defect; do not "fix" |

Most CORAL misses land in the last row — that is the documented, expected outcome (see
`DATASET_FIT_SCAN.md` → "CORAL smoke run — captured-dose triage"). A run with **0** adapter
hits means the dataset is structurally fit; stop, don't invent a fix.

## Step 4 — if a real fix is owed, add a regression test

Mirror the tau adapter fix (commit `ec3f5de`): patch the smallest site (adapter guard /
config knob / resolver), then add a test that reproduces the exact bad draw — the raw
turn shape for an adapter fix, or the specific deictic query for a resolver fix — so the
junk-turn / bad-rewrite can't silently return.

## Files

- `scripts/triage_draws.py` — the deterministic reducer (this skill's workhorse).
- `scripts/scan_dataset_fit.py` — the sibling *offline* structural scan (pre-run, no capture).
- `DATASET_FIT_SCAN.md` — the running record of fit findings; append new run triage there.