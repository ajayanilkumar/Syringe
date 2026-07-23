# dev_ajay branch — summary of changes vs. main

Branch: `dev_ajay` (2 commits ahead of `main` as of 2026-07-24)
Commits: `647597d`, `983ddaf`

Scope: bring B2 (LoCoMo, Colab) to the same 9-baseline parity as B1/B3, move
it to a bigger local model on an L4/A100 GPU, and make its checkpoints
survive a Colab runtime disconnect.

## 1. Model swap: e2B → 12B Q8 (`gemma-4-12b-it-UD-Q8_K_XL.gguf`)

- `scripts/download_local_models.py` — new `"12b-q8"` registry entry
  (`unsloth/gemma-4-12b-it-GGUF`, `gemma-4-12b-it-UD-Q8_K_XL.gguf`, 13.6GB,
  near-lossless 8-bit — not the QAT-Q4 12B, not the old e2B 3.35GB model).
  Also fixed a latent bug: `download_llm()` used to re-guess the remote
  filename via a `"q4_0"` heuristic instead of using each `GGUF_MODELS`
  entry's known filename directly — harmless for the old single-file repos,
  would have silently grabbed the wrong file on unsloth's 20+-file repo.
- B2 notebook's setup cell — `GGUF_MODEL`, `GGUF_TAG` updated; model-audit
  print block updated to describe the new model.

**Requires an L4/A100-class GPU (24GB+ VRAM). A T4 (15GB) will OOM on model
load alone.**

## 2. Full 9-baseline parity (`full_history, sliding_window_k3,
   recent_history, resum, langmem, llamaindex, mem0, amem, zep`)

B2 previously had only 7 non-syringe conditions (no `sliding_window_k3`, and
`zep` was excluded outright). Both gaps closed:

- **`sliding_window_k3`** — new `SlidingWindowConvContext` class in
  `syringe/eval/convmem/agent.py`: fixed last-*k*-exchange window (distinct
  from `RecentHistoryConvContext`'s token-budget window), mirroring
  `cosql.agent.SlidingWindowCoSQLContext` / `tau2.agent.SlidingWindowLLMAgent`.
  Exported from `syringe/eval/convmem/__init__.py`; registered in
  `scripts/run_convmem_local.py` under the `--sliding-window-k` CLI flag
  (new, default 3). Two new unit tests in `syringe/tests/test_convmem.py`.
- **`zep`** — `ZepGraphitiMemory` (`syringe/eval/memory_baselines.py`) now
  accepts a `base_url` param, threaded into `graphiti_core`'s
  `LLMConfig`/`OpenAIEmbedderConfig`/reranker config (all three already
  supported it upstream; it just wasn't wired through before). This lets zep
  route to a local llama-server instead of requiring the real OpenAI API.
  `ZepConvContext` (`convmem/agent.py`) now reads `OPENAI_BASE_URL` from the
  environment and passes it through automatically — same convention
  langmem/llamaindex/mem0 already use for local routing. `run_coral.py`'s
  zep factory got the identical fix (was previously hard-excluded from
  local/gguf sweeps with a stale "no local-server route" comment).

B2's notebook: `CONDITIONS` comment updated to the full 9; color map
extended to 9 colors; observability-coverage docstring updated.

## 3. Drive-backed checkpointing (Colab persistence)

**Root cause fixed**: `syringe/eval/run_id.py`'s `ckpt_path()` /
`log_path()` / `latest_run_id()` always resolved against a hardcoded
`"results"` directory. On Colab that's `/content/Syringe`'s ephemeral local
disk — wiped on every runtime disconnect or recycle. No Drive integration
existed anywhere in the repo before this branch.

- `run_id.py` — all three functions now resolve their base directory from
  `SYRINGE_RESULTS_DIR` (env var, defaults to `"results"` — **zero behavior
  change for local/CI/B1/B3 runs**).
- B2 notebook — new cell right after the Colab-setup cell: detects Colab,
  mounts Google Drive, sets `SYRINGE_RESULTS_DIR =
  "/content/drive/MyDrive/syringe_results"`. On a local kernel it's a no-op
  print. Also fixed one spot that bypassed `run_id.py` entirely — the
  `latest_ckpt()` glob-pattern cell had `"results/convmem/..."` hardcoded
  directly; now reads `SYRINGE_RESULTS_DIR` the same way.
- **Effect**: a Colab disconnect mid-sweep now loses at most the one
  `(condition, N)` block in flight, not the whole run — `latest_run_id()`
  correctly resumes from Drive on reconnect.
- **Not covered**: B4 (CORAL)'s checkpointing is structurally different —
  it never went through `run_id.py`; `--out` is hardcoded directly in both
  `run_coral.py`'s default and the B4 notebook's cells. Needs its own,
  separate fix. B5 (LongMemEval) uses the same `run_convmem_local.py` /
  `run_id.py` path as B2, so it needs the identical Drive-mount cell added
  but no backend changes — not yet done.

## 4. Branch-targeting fix

B2's Colab setup cell originally did `git checkout main && git reset --hard
origin/main` unconditionally — would have pulled `main` on the Colab VM and
silently missed every change above. Now parameterized via a `BRANCH =
"dev_ajay"` variable at the top of the cell; switch it back to `"main"`
once this branch is merged. The cell also prints a `sliding_window_k3
registered: True/False` check so a run confirms it actually picked up the
right branch before proceeding.

## 5. `llama_server.py` — parallelism investigated, not implemented

Explored adding `--n_parallel` to the local `llama_cpp.server` launch so
concurrent conditions could genuinely run in parallel on the GPU instead of
serializing. Found the installed `llama-cpp-python` server (0.3.32) has no
multi-slot/parallel-request support at all — verified against its own
source, no such flag exists. Real parallelism would need the separate
upstream C++ `llama-server` binary (which does support `--parallel`), but
that requires a from-source CUDA build (~20-30 min) on every fresh Colab
session, since Colab doesn't persist a compiled binary across reconnects.
Judged not worth the added friction/fragility for this notebook — reverted
the attempt, left a docstring in `llama_server.py` explaining why, in case
it's revisited later. **B2 still runs conditions sequentially, one blocking
subprocess at a time.**

## Known open issue (not fixed on this branch): double-model-load OOM on
   sub-24GB GPUs

`scripts/run_convmem_local.py` unconditionally starts the local
`llama_cpp.server` subprocess (loading a full copy of the GGUF model) *and*
separately loads a second in-process copy via `GGUFLocalLLM` for the
agent/summary/reasoning LLMs — whenever `--provider gguf`, regardless of
whether the run's `--conditions` actually includes any framework baseline
(mem0/langmem/llamaindex/amem/zep). At the 12B-Q8 (13.6GB) model size, that's
~26GB of model weights alone, which OOMs on a 22.5GB L4 even for a
`full_history`-only SMOKE run (confirmed live: `cudaMalloc failed: out of
memory` allocating a 12,990 MiB buffer with only 2312 MiB free). **Verified
workaround: run on an A100 (40GB+) instead** — confirmed working live. The
proper fix (gate the server start behind whether framework baselines are
actually requested) was scoped but deliberately not applied this session per
user direction ("leave it, I used an A100 and it works").

## Files changed

```
notebooks/aaai_evals/B2_locomo_baselines_colab.ipynb   (rewritten)
scripts/download_local_models.py
scripts/run_convmem_local.py
scripts/run_coral.py
syringe/eval/convmem/__init__.py
syringe/eval/convmem/agent.py
syringe/eval/memory_baselines.py
syringe/eval/run_id.py
syringe/tests/test_convmem.py
syringe/utils/llama_server.py
```

10 files changed, 397 insertions(+), 1880 deletions(-) (B2 notebook's output
cells from the old model/7-condition run were cleared, accounting for most
of the deletions).

All non-notebook changes covered by existing + new unit tests; 57 passed, 1
skipped as of the last full regression run on this branch.
