# Syringe — Setup for Running the Benchmarks & Baselines

This is the collaborator-facing guide: clone the repo, follow the sections for
the benchmarks you need, and verify with the commands at the end of each
section. Everything was pinned from the working research environment
(2026-07-16, macOS/arm64, Python 3.13; Linux works the same unless noted).

**The 60-second orientation:** there are THREE virtualenvs, because two
benchmarks pin dependencies that conflict with the main stack:

| venv | Python | used for | why separate |
|---|---|---|---|
| `.venv` | 3.13 | Syringe + CoSQL, convmem, CORAL, tau-bench v1, all baselines, observability | the main stack |
| `.venv-tau2` | 3.13 | tau2-bench only | tau2 pins conflicting litellm/fastapi |
| `.venv-appworld` | 3.11+ | AppWorld **sandbox server only** | AppWorld needs pydantic v1 |

API keys go in a `.env` at the repo root (auto-loaded by every script):

```bash
OPENAI_API_KEY=sk-...      # required for any LLM-backed run (default provider)
GOOGLE_API_KEY=...         # optional legacy Gemini paths only
```

---

## 0. Base install (required for everything)

```bash
git clone <this repo> && cd Syringe
python3.13 -m venv .venv && source .venv/bin/activate
pip install -e . -r requirements/eval-main.txt
```

**Verify (no API keys needed — the suite is fully offline):**

```bash
python -m pytest -q          # expect ~288 passed, ~31 skipped, ~15s
```

Skips are normal: they're dataset-gated tests (enable by installing the data
below), tau2 tests (run those in `.venv-tau2`), and live-LLM tests (gated
behind `SYRINGE_LIVE_TESTS=1` on purpose — a quota-exhausted key hangs them).

---

## 1. What can you run with NO API key at all?

- the full offline test suite (above);
- **CORAL's free conditions** (`raw, recent_window, full_history,
  gold_rewrite`) — pure BM25, zero LLM calls (§4);
- the observability UI over any previously captured `.syringe/observability.db`;
- the harness-contract validator:
  `python -m syringe.observability.validate`.

Everything else makes LLM calls. Rough smoke costs on `gpt-5.4-mini`/nano
(measured): CoSQL ~$0.05–0.10/dialogue, tau2 ~$0.06/task, AppWorld
~$0.05–0.10/task, CORAL syringe arms ~$0.50/session. **Read
`AAAI_EXECUTION_SCOPE.md` before anything bigger than a smoke.**

---

## 2. CoSQL — native + CoSQL-Long (main venv)

**Data (~930MB):** download `cosql_dataset` from the official page
(https://yale-lily.github.io/cosql — Google Drive link) and unzip so you have
`data/cosql_dataset/{sql_state_tracking,tables.json,database/...}`. A custom
location works via `export COSQL_DIR=/path/to/cosql_dataset`.

```bash
# smoke: 5 dialogues, 3 conditions (~$1)
python scripts/run_cosql.py --mode native --tasks 5 \
    --conditions full_history,sliding_window_k3,syringe --provider openai
# interference regime (interleaved + callbacks):
python scripts/run_cosql.py --mode long --tasks 5 \
    --conditions full_history,sliding_window_k3,syringe --provider openai
```

All eight conditions: `full_history, sliding_window_k3, recent_history,
resum, langmem, llamaindex, mem0, syringe`. The framework baselines
probe-construct at startup and **skip loudly** if their package is missing —
no silent absence. Results checkpoint to `results/cosql_*.jsonl` (resumable;
delete/move the file for a fresh run). Analysis helpers:
`syringe.eval.cosql.analysis` (accuracy + recall@k by callback distance).

---

## 3. Convmem — LoCoMo / LongMemEval accumulation (main venv)

**Data:** place in `data/convmem/`:
- `locomo10.json` (~3MB) — from the official LoCoMo release
  (https://github.com/snap-research/locomo).
- `longmemeval_s.json` (~277MB, optional — currently scope-cut from the
  paper) — from the LongMemEval release (https://github.com/xiaowu0162/LongMemEval).

Runner: `notebooks/evals/convmem_accumulation.ipynb` (checkpointed, resumable;
config cell at the top: `N_GRID`, `MODE='interleave'`, `MAX_QA`, conditions).
Conditions: `full_history, recent_history, langmem, resum, llamaindex, mem0,
zep, amem, syringe`. A-Mem needs `OPENAI_API_KEY`; Zep/Graphiti runs fully
local. For the Colab/local-GPU variant see
`notebooks/aaai_evals/colab_t3_bringup.ipynb`.

---

## 4. CORAL — conversational retrieval under interference (main venv)

**Data (~500MB) into `data/coral/`:**

```bash
mkdir -p data/coral && cd data/coral
B=https://huggingface.co/datasets/ariya2357/CORAL/resolve/main
curl -sL $B/test/new_test_conversation.json -o new_test_conversation.json
curl -sL $B/test/new_test_qrel.trec        -o new_test_qrel.trec
curl -sL $B/test/test_rewrite_new.jsonl    -o test_rewrite_new.jsonl
curl -sL $B/passage_corpus.json            -o passage_corpus.json   # 283MB
cd ../..
```

```bash
# FREE conditions — no API key, no LLM calls (first run builds a cached
# BM25 index over the 200K-passage corpus, ~1-2 min):
python scripts/run_coral.py --sessions 3 --group-size 4 \
    --conditions raw,recent_window,full_history,gold_rewrite
# paid arms (~$0.50/session):
python scripts/run_coral.py --sessions 3 --group-size 4 \
    --conditions syringe,syringe_no_entities --observe
```

Draw policy note: CORAL ingests every turn but draws only on gold-annotated
turns (documented protocol economics — see the module docstring in
`syringe/eval/coral/runner.py`).

---

## 5. tau-bench v1 — retail/airline (main venv)

Installed by `requirements/eval-main.txt` (git package). No dataset download —
tasks ship with the package. The user simulator is also an LLM (same key).

```bash
python scripts/run_taubench.py --env retail --tasks 2 \
    --conditions full_history,syringe --observe
```

---

## 6. tau2-bench — telecom/retail/airline, dual-control (own venv)

```bash
uv venv .venv-tau2 --python 3.13         # plain python -m venv also works
uv pip install --python .venv-tau2/bin/python -e . -r requirements/tau2.txt
git clone --depth 1 https://github.com/sierra-research/tau2-bench data/tau2-bench
```

```bash
source .venv-tau2/bin/activate
export TAU2_DATA_DIR=$PWD/data/tau2-bench/data
# offline contract tests for the Syringe adapter (no API key):
python -m pytest syringe/tests/test_tau2_agent.py -q     # expect 9 passed
# smoke (~$0.06/task/condition):
python scripts/run_tau2.py --domain telecom --tasks 2 \
    --conditions llm_agent,syringe_agent --observe
```

Gotcha: if a `results/tau2_<cond>_<domain>.json` from a previous run exists,
tau2 prompts interactively to resume — move it aside for scripted runs.

---

## 7. AppWorld — sandboxed app tasks (own venv for the SERVER only)

```bash
python3 -m venv .venv-appworld
.venv-appworld/bin/pip install -r requirements/appworld.txt
.venv-appworld/bin/appworld install
# --root data/appworld: keeps AppWorld's data under data/appworld/ so its
# download can't clobber other datasets (see §9 trap 7). ~180MB.
.venv-appworld/bin/appworld download data --root data/appworld
```

Start the sandbox (leave it running; the eval talks to it over REST). Run it
from the REPO ROOT with no ``--root`` flag — AppWorld resolves its data as
``./data`` relative to the cwd, and this repo keeps the AppWorld payload
(``api_docs/ base_dbs/ tasks/ datasets/``) directly under ``data/``:

```bash
.venv-appworld/bin/appworld serve environment --port 8123 --no-show-usage
```

Then, from the MAIN venv (`APPWORLD_DATA_DIR` tells the runner where the
isolated data lives — it reads task ids locally, not just over REST):

```bash
source .venv/bin/activate
export APPWORLD_DATA_DIR=$PWD/data/appworld/data
python scripts/run_appworld.py --tasks 3 --split train \
    --conditions full_history,syringe --observe
```

---

## 8. Observability UI (optional but recommended)

Every `--observe` run captures full session internals to
`.syringe/observability.db`. To browse (needs node/npm for the UI):

```bash
source .venv/bin/activate
python -m syringe.observability.server &        # REST on :8848
cd syringe/observability/ui && npm install && npm run dev   # UI on :5892
```

Check any captured run against the harness contract:

```bash
python -m syringe.observability.validate        # expect all [OK]
```

---

## 9. Known traps (each of these cost us real time)

1. **Never install tau2 or appworld into the main venv** — dependency
   conflicts are the entire reason they're isolated (see the headers of
   `requirements/tau2.txt` / `requirements/appworld.txt`).
2. **Checkpoints skip completed work**: `results/*.jsonl` files are resumable
   checkpoints. Re-running with the same file yields *no new work* (and no
   new observability capture). Move the file aside for a fresh run.
3. **Live-LLM tests hang on quota-exhausted keys** — that's why they're
   gated behind `SYRINGE_LIVE_TESTS=1`; leave them off unless you have quota.
4. **Short tasks may show empty doses** for tool-agent benchmarks — that's
   correct behavior, not a bug: the verbatim recent window carries everything
   and memory only becomes load-bearing when history outgrows it
   (ENGINEERING.md → "Harness contract").
5. **Budget flags**: tool-agent scripts default to `--budget 16000`
   (production-realistic). The paper's budget sweep varies this deliberately.
6. **macOS + python3.13**: tau2 needs `audioop-lts` (already in
   `requirements/tau2.txt`) because stdlib `audioop` was removed in 3.13.
7. **`appworld download data` wipes its whole root's `data/`**: it removes and
   recreates `<root>/data`, not just an AppWorld subfolder. Run bare (root = `.`)
   it nukes the top-level `data/` — deleting any CoSQL/convmem/CORAL data there.
   The §7 commands avoid this by passing `--root data/appworld` on both
   `download` and `serve` (and `APPWORLD_DATA_DIR` on the run), so the wipe is
   confined to `data/appworld/data`. Keep those flags if you copy the commands.
