# Syringe Observability

See **everything** inside a Syringe session — every ingest, every draw, the
assembled dose, the cascade decisions, and the Tier-1 clusters as they evolved
— in a local console UI. Runs and sessions are captured to a local SQLite file
and stay browsable after you shut down the UI and backend.

## How it fits together

```
  SessionGraph (observe=True)         durable capture              serve + view
  ─────────────────────────  ──────────────────────────  ──────────────────────
  inject() / draw()  ──▶  Recorder  ──▶  SQLite store  ──▶  FastAPI  ──▶  React UI
                          (turns/draws/            (.syringe/          (console)
                           snapshots/spans)         observability.db)
```

- **Store** (`store.py`) — one SQLite file, tables for sessions / turns /
  draws / snapshots (clusters at each point) / artifacts (Tier-3 tool-output
  data, full raw content) / spans / **eval_runs** (the AAAI results ledger —
  see below). Survives shutdown.
- **Capture** (`recorder.py`) — opt-in; hooks a SessionGraph and writes its
  history. Off by default, zero overhead, never breaks a run.
- **Server** (`server/`) — read-only REST over the store, and serves the UI.
- **UI** (`ui/`) — React + Vite + Tailwind console.

## 1. Capture a run

Turn capture on for any run — env var or constructor flag:

```python
import os; os.environ["SYRINGE_OBSERVE"] = "1"       # global
# or per graph:
sg = Syringe(..., observe=True, observe_label="my run")
```

Captured to `.syringe/observability.db` (override with
`SYRINGE_OBSERVABILITY_DB`). Embeddings are excluded (large, not UI-useful);
everything else — exchange, summary, entities, tool calls, dose, route/cascade
trace, cluster snapshots, and the span timing tree — is stored.

## 2. Run the backend

```bash
pip install -e ".[observability]"          # fastapi + uvicorn
python -m syringe.observability.server     # http://127.0.0.1:8848
# custom db: python -m syringe.observability.server --db path/to.db
```

## 3. Run the UI

**Dev** (hot reload, proxies /api to the backend):

```bash
cd syringe/observability/ui
npm install
npm run dev                                # http://localhost:5892
```

**Production** (one process — the backend serves the built UI):

```bash
cd syringe/observability/ui && npm run build
python -m syringe.observability.server     # UI now at http://127.0.0.1:8848
```

## What you can see

- **Sessions rail** — every captured run, newest first, with turn/draw counts.
- **Timeline** — each ingest (Turn N) and draw (#N) in order. Click any event.
  - *Ingest*: the exchange, `turn_summary`, entities/keyphrases/resources,
    tool calls, and the source-of-truth messages.
  - *Draw*: query → resolved query, routed clusters, ranked scored turns,
    per-layer cascade reasoning, and the rendered **Dose**.
- **Clusters** (right pane) — Tier-1 clusters + summaries + membership **as of
  the selected point** ("after N turns"). Scrub the timeline to watch them form.
- **Trace tab** — the full span tree per operation (ingest/draw), nested with
  timings and ok/degraded/error status — the internal decision + timing path.

## The AAAI results ledger (`eval_runs`)

Every final paper-table run logs one auditable row via
`syringe.observability.evallog.log_eval_run(...)`: benchmark, condition,
split, seed, params, models, the final metrics, the git commit, cost, which
paper table/figure it feeds, and the observability session ids it produced.
Dual-written to the store (`GET /api/runs`) and to append-only
`results/aaai_runs.jsonl`, so a reviewer can go from a paper table cell to
the exact run to the per-turn internals in this UI. See
`notebooks/aaai_evals/` and `AAAI_EXECUTION_SCOPE.md` for how each table is
produced.

## API

`GET /api/sessions`, `/api/sessions/{id}` (+ `/turns` `/draws` `/snapshots`
`/artifacts` `/spans` `/full`), `/api/sessions/{id}/snapshot?turn_count=N`
(cluster state at a point), `GET /api/runs` (+ `?benchmark=` filter — the
eval_runs ledger), `DELETE /api/sessions/{id}`.
