# Dataset-Fit Scan — AppWorld · CORAL · LongMemEval

Purpose: before spending any API budget on `--observe` runs, verify that each
benchmark's turns map cleanly onto Syringe's ingest path — i.e. that the adapter
is not manufacturing **junk turns** from structural quirks in the raw data.

This is motivated by a prior fix to the **tau adapters** (commit `ec3f5de`): tau2
conversations open with the agent's *"Hi! How can I help you today?"* greeting;
eager ingest turned that leading assistant-only block into a **junk turn 0** that
then dominated the dose on nearly every draw (25 tokens of greeting noise in every
prompt). The fix: skip exchanges with no user message and no tool step. The lesson:
a systematic structural quirk in one position of every conversation can silently
poison retrieval and the headline metric.

## Cost model — why this scan is free

API cost in Syringe comes from **`inject` (summary LLM) and `draw` (embeddings +
reasoning cascade)** — never from reading a dataset. This scan stops *before* those
calls. It inspects the **input** to the adapter, not the memory it would build:

| Operation | API? |
|---|---|
| Parsing raw dataset JSON | No |
| Checking turn structure (opening role, duplicates, empties, tool presence) | No |
| Adapter message-shaping (`split_into_exchanges`, `coerce_message`) | No |
| `sg.inject(...)` / `sg.draw(...)` / `OpenAIEmbeddingModel()` | **Yes** |

Reproduce: `python scripts/scan_dataset_fit.py` (main `.venv`, no key needed).

## What the scan checks

- **Leading non-user block** — the tau2 pathology (assistant/greeting turn 0).
- **Duplicate consecutive statements** — a repeated opener acting as a dead turn.
- **Empty question / response / content** — turns that ingest as noise.
- **Odd roles** — anything outside `user`/`assistant`.
- **AppWorld shaping** — a dry-run of `split_into_exchanges` on the exact
  assistant(code)+tool(output) shape the adapter injects per REPL step.

## Results (scanned 2026-07-18)

| Benchmark | Scope scanned | Structural verdict |
|---|---|---|
| **CORAL** | 40 convs / 128 turns | ✅ Clean — 0 empty Q, 0 empty A, 0 duplicate openers; every turn is a real user→agent Q/A pair. |
| **LongMemEval** | 40 instances / 1,952 sessions / 20,033 msgs | ⚠️→✅ 174/1,952 sessions open with an **assistant** message (not greetings — substantive answers). **Investigated: benign.** |
| **AppWorld** | adapter shaping dry-run | ✅ Per-step assistant+tool exchange kept correctly; greeting-only block correctly dropped by the guard. |

### LongMemEval — the 174 assistant-opening sessions (investigated, benign)

These looked like the tau2 pattern but are **not** a fit problem. The convmem
Syringe adapter (`syringe/eval/convmem/agent.py`, `record()`, ~line 330) injects
**every dialogue line as a standalone `role="user"` message**, regardless of its
original role, and **skips empty content**. Rationale in-code: LoCoMo/LongMemEval
use speaker *names* (preserved in the content), not user/assistant turn-pairs — so
each utterance is one single-message exchange. Because there is no user/assistant
pairing, an assistant-first session cannot leave a dangling junk turn 0. The tau2
failure mode is structurally impossible on this path. **No change needed.**

### AppWorld — shaping note

**AppWorld is a ready-made dataset and is populated on disk** (732 task dirs) —
but, unlike CORAL/LongMemEval, an AppWorld *task* is not a pre-written
conversation. Each task is a spec + a simulated world + graders:

```
data/appworld/data/tasks/<id>/
├── specs.json      # the instruction (e.g. "request money on venmo ...")
├── dbs/            # the simulated world: venmo, gmail, amazon, splitwise ...
└── ground_truth/   # state-based unit tests (evaluation.py) that grade the run
```

There is no dialogue in the dataset. The **conversation is generated at runtime**:
an agent solves the task by writing Python against the AppWorld sandbox (457 APIs
across 9 apps), and each REPL step's `assistant(code) + tool(output)` is what gets
ingested. This is why AppWorld alone needs the sandbox server running
(`appworld serve environment` in `.venv-appworld`) and incurs full agent-rollout
cost — CORAL/LongMemEval only replay text.

Because there is no conversation file to scan, this scan validates the **shaping
logic** instead: each REPL step is injected as one exchange via `record()`
(`syringe/eval/appworld/agent.py:446`); there is no per-step user message (the task
instruction is standing context). The dry-run confirms:

- one REPL step → 1 exchange, retained (has a tool message).
- a greeting-only block → dropped by the same guard used in the tau adapters.
- Note: `split_into_exchanges` groups *all* consecutive non-user messages into one
  exchange, so a multi-step stream collapses to a single exchange. AppWorld avoids
  this by injecting **per step** (one `inject_messages` call each). This is correct
  today but is a constraint to preserve — batching multiple steps into one
  `split_into_exchanges` call would merge distinct steps into one turn.

## Recording AppWorld runs as a reusable reference baseline

The baseline condition for AppWorld is `full_history` (the agent gets every prior
`(code, output)` step, no Syringe). Running it once with `--observe` writes an
`eval_runs` ledger row (`benchmark=appworld, condition=full_history`, plus `seed`,
`params`, `models`, `git_commit`, `metrics`) — **that row is the reusable reference
bar.** When Syringe changes, re-run only the `syringe` arm and compare against the
stored `full_history` row; the baseline is not re-run unless the task set, model,
or AppWorld env version changes.

**Save the recorded conversation to a file.** Today `--observe` captures the full
per-step trajectory into `.syringe/observability.db` (recoverable from there), but
`run_appworld.py` does **not** yet write a standalone transcript file the way the
tau2 runner does (`results/tau2_{cond}_{domain}.json`). A baseline run should also
persist its recorded conversation to a self-contained results file (e.g.
`results/appworld_{cond}_{split}.json`) so the reference artifact is portable and
diffable without the DB. **TODO: add transcript persistence to `run_appworld.py`
(parity with the tau2 runner).**

**Boundary — one condition's recording cannot stand in for another.** In AppWorld
the conversation is generated at runtime and the trajectory depends on the memory
the agent is given, so a `full_history` recording cannot be replayed "as" the
`syringe` arm — each condition is its own live rollout. (This differs from
CORAL/LongMemEval, where the conversation is fixed dataset text replayed identically
across conditions.)

### Caveat — a single run is a point estimate

AppWorld rollouts are **non-deterministic** (LLM sampling), so one recorded run is a
point estimate. For a reference baseline you compare against repeatedly, either:

- fix a seed and accept it's one sample, or
- run the baseline over a few seeds and store the mean — sturdier for the paper.

For a smoke (2–3 tasks) one recorded run is fine as a sanity reference; for the
actual paper number you'd want the multi-seed version.

## CORAL smoke run — captured-dose triage (first `--observe` run)

The offline scan above only proves the **raw input** is clean. This section records
the first **captured** run, which confirms what the **dose** actually contained and
turns the headline recall gap into a per-draw failure classification.

**Run:** CORAL, 2 interleaved session-groups (group-size 4), `--observe`, conditions
`recent_window` (free baseline) + `syringe`. Written to `results/coral_smoke.json`
(scored details) and `.syringe/observability.db` (per-draw `resolved_query`,
`query_entities`, `dose_text`).

### Numbers

| Condition | r@5 | r@10 | r@20 | MRR |
|---|---|---|---|---|
| `recent_window` (baseline) | 0.071 | 0.088 | 0.092 | 0.052 |
| **`syringe`** | **0.336** | **0.496** | **0.615** | **0.369** |

**~5.6× recall@10** over the recent-window baseline in the interleaved-interference
regime CORAL is built to stress — Syringe's query resolution is doing real work.

### Failure triage (49 gold draws)

Deterministic classification (no LLM, no re-run — reads `results/coral_smoke.json`
joined to the captured draws):

- **35 hit** (gold passage in top-20), **14 missed** (`rank` is `null`).
- Of the 14 misses: **3 still carry deictic terms** ("it", "his", "the second") in
  the resolved+entity-expanded retrieval query → **resolver candidates**.
- The other **11 have clean, entity-expanded queries** (e.g. `"Brian Davies early
  life education…"`) that simply didn't surface the gold passage in BM25's top-20 →
  **lexical retriever-ceiling**, not an ingest/resolution defect.
- **0 structural/adapter fit bugs** — consistent with the offline verdict that CORAL
  is structurally clean. **No adapter fix is owed here.**

The payoff: triage turns "14/49 gold missed" into "**3 resolver candidates, 11
retriever-ceiling, 0 fit bugs**" and tells you where *not* to spend time. Only the 3
deixis misses are worth opening in the portal individually.

Each failure maps to one of three fix sites — **adapter** (ingest shaping),
**config** (budget/threshold), or **resolver** (query rewrite). Reproduce the triage:

```
python scripts/triage_draws.py results/coral_smoke.json --db .syringe/observability.db
```

### Why the DB shows three `coral · syringe` sessions

The captured DB holds **three** sessions, but the run was **not** executed three
times. It is **1 pre-existing cached session** (26 turns / 11 draws, from an earlier
smoke) **+ 2 fresh interleaved session-groups** from this run (33 turns / 18 draws
and 39 turns / 29 draws). The smoke replayed two interleaved session-groups; the
older orphaned session predates it. (Turn counts exceed draw counts because ingest
fires on every turn but a draw fires only on gold-annotated turns.)

## Limits of the free scan (still require a captured run)

1. It confirms the **raw input** is clean, not what the **dose** contains after
   routing. The tau2 bug also involved a verbatim-window exclusion interaction that
   only appeared in the captured dose.
2. AppWorld's true per-step dose quality can only be seen in an `--observe` run.

## Status & next step

- [x] Free structural scan across CORAL / LongMemEval / AppWorld — **no blocking
      fit issues found; the one flagged pattern (LongMemEval) is handled correctly.**
- [x] Smoke `--observe` run — **CORAL done** (dose confirmed clean; triaged, see the
      captured-dose section above). AppWorld / LongMemEval smokes still pending, plus
      recording `eval_runs` ledger rows via the ledger-writing paths (`run_appworld.py`;
      `aaai_evals/T4` CORAL; `aaai_evals/T3` LongMemEval).
- [x] Add standalone transcript persistence to `run_appworld.py`
      (`results/appworld_{cond}_{split}.json`, parity with the tau2 runner) so a
      recorded baseline run is a portable reference artifact, not only a DB capture.
      **Implemented** — also links captured `session_ids` into the `eval_runs` row.
- [x] Promote the inline draw-triage into a reusable reducer +
      skill: `scripts/triage_draws.py` (deterministic, no API) and the `recall-triage`
      skill that wraps it with the fix-site decision tree. Scoped to recall benchmarks
      (CORAL, LongMemEval); it rejects task-completion runs like AppWorld with a clear
      message (no gold turns / no retrieval rank to triage).
- [ ] For paper-grade AppWorld baselines, run `full_history` over multiple seeds
      and store the mean (single run = point estimate; see caveat above).
