# rerun_v2 — Syringe-only rerun across all four benchmarks

Four notebooks that re-run **Syringe alone** on tau2, CoSQL, LoCoMo and CORAL,
into a **brand-new namespace** with granular, pause-anywhere checkpointing.

| notebook | benchmark | scope | cap |
|---|---|---|---|
| `R1_tau2_syringe.ipynb`   | tau2 telecom | 114 tasks, `syringe_agent`            | $30 |
| `R2_cosql_syringe.ipynb`  | CoSQL        | `native` + `long`                     | $16 |
| `R3_locomo_syringe.ipynb` | LoCoMo       | interleaved N = 1, 3, 6               | $20 |
| `R4_coral_syringe.ipynb`  | CORAL        | G1 (native) + G4 (interference)       | $10 |

Total capped at **$76** against an **$84** budget. Caps are enforced, not
advisory: the meter reads the API's own `usage` and aborts the run at a
checkpointed boundary when it trips.

Run them in any order. Each is independent and independently resumable.

## Isolation

Nothing here touches the previous campaign. `_scope.py` repoints the process
before any `syringe` import:

* `SYRINGE_HOME` → `runs/v2/syringe_home/` → **a new `observability.db`**
  (the existing `.syringe/observability.db`, 5591 sessions, is untouched)
* `SYRINGE_RESULTS_DIR` → `runs/v2/results/` → new checkpoints
* explicit `--out` paths for CORAL / CoSQL / tau2
* tau2 also gets `--run-tag _v2`, which namespaces **tau2's own** resume
  checkpoint — without it `auto_resume` would inherit the previous run's
  finished tasks and silently under-run

Change `RUN_TAG` in `_scope.py` to start another clean campaign.

## Pause and resume

Interrupt any run cell. The kernel-stop is forwarded to the driver, which
flushes its checkpoint and exits; re-running the same cell resumes. Nothing
already paid for is re-paid.

| benchmark | checkpoint granularity |
|---|---|
| tau2   | per task (tau2's `auto_resume`) |
| CoSQL  | per dialogue (fsync'd JSONL line) |
| LoCoMo | per QA, **and per 25 turns during ingest**, and per (condition, N) block |
| CORAL  | per session (sidecar progress file), and per condition |

### The LoCoMo ingest gap (fixed here)

Ingest is the expensive half of a LoCoMo block — a ~6-call cascade per turn, so
N=6 is thousands of sequential calls. Previously the block checkpoint only fired
once ingest **and** every QA had finished, so pausing during ingest discarded all
of it. `run_block` now snapshots the serialized memory every `--ingest-every`
turns (default 25) into `<ckpt>.ingest/` and restores from it on resume.

The snapshot is fingerprinted against the exact turn sequence: change
`--n-grid` / `--max-turns` / `--mode` and it re-ingests from scratch rather than
resuming onto a mismatched index (which would attribute provenance to the wrong
turns and silently corrupt recall@k).

## Interpreters

tau2 runs in `.venv-tau2` (its dependencies conflict with the main venv);
everything else runs in `.venv`. `_scope.python_for()` picks the right one and
the setup cell prints it.

## Cost telemetry

`syringe/eval/spend.py` meters every Syringe LLM call from the API's own `usage`
and persists a tally per benchmark to `runs/v2/results/spend/<bench>.json`.
It auto-installs whenever `SYRINGE_SPEND_FILE` is set, so no driver needed
changing. `S.spend()` reports the whole campaign and is safe to call from a
second kernel mid-run.

**One documented blind spot:** tau2 drives its agent and user-simulator through
its own litellm stack, which never touches Syringe's LLM layer. The tau2 figure
therefore covers the Syringe memory cascade only — the agent/user side must be
read from tau2's own per-simulation usage. `report()` labels this.

## Regenerating the notebooks

They are built from source so the four cannot drift apart:

```bash
python scripts/build_rerun_v2_notebooks.py
```

Edit `scripts/build_rerun_v2_notebooks.py`, not the `.ipynb` files.
