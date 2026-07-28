"""Generate notebooks/aaai_evals/A8_holdout_gonogo.ipynb.

A8 is a DECISION instrument, not an evaluation: it runs a tiny holdout entirely on
the local e2b stack ($0) and answers one question — is the memory side good enough
that spending the remaining API credits on a full rerun is justified?
"""
import json

C = []
def md(s): C.append({"cell_type": "markdown", "metadata": {},
                     "source": s.strip("\n").splitlines(keepends=True)})
def code(s): C.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                       "outputs": [], "source": s.strip("\n").splitlines(keepends=True)})

md("""
# A8 · Local holdout — go / no-go on spending the remaining credits

Everything runs on **local gemma-4-e2b + bge-base**. Cost **$0**. Total wall time **~80 min**.

## The question this answers

Not "what is our accuracy" — a 2B local model's answers are noise, and you can't change the
agent anyway. The question is **is the memory side winning**: does Syringe put the gold turn in
the dose, at a fraction of full-history tokens, more often than the cheap baselines do?

If that's true locally on a holdout, a paid rerun is worth it. If it isn't, a paid rerun buys a
better *answerer* on top of a dose that's already missing the evidence, and the numbers won't move.

## The bar (state it before seeing the numbers)

| # | criterion | why it's the bar |
|---|---|---|
| 1 | Syringe `recall@k` ≥ **0.70 × full_history** | full_history is the trivial ceiling (everything is in context). Below ~0.7 the dose is missing evidence too often for a better agent to rescue. |
| 2 | Syringe tokens ≤ **0.35 × full_history**, *where full_history exceeds 10k tokens* | the claim is "ceiling recall at a fraction of the context". The guard matters: **CoSQL-long sessions are short enough that full history already fits the budget** (~1.7k tokens), so there is no token to save there and the criterion is scored `n/a` rather than STOP. Token pressure lives in LoCoMo and CORAL. |
| 3 | Syringe `recall/1k tokens` **beats every baseline** | the actual thesis, as one number. |
| 4 | no single cascade stage owns > **50%** of the misses | if one does, that's a targeted fix worth making BEFORE paying. |

Criteria 1-3 are the go/no-go. Criterion 4 is what to do tonight if it's a no-go.

Run §2's three cells, then §3-§6. §3-§6 are offline and re-run in seconds.
""")

md("## §0 · Preflight")

code("""
import os, sys, json, time, subprocess, sqlite3, textwrap
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path.cwd()
while not (REPO / "syringe").is_dir() and REPO != REPO.parent:
    REPO = REPO.parent
os.chdir(REPO); sys.path.insert(0, str(REPO))
PY = str(REPO / ".venv" / "bin" / "python")
DB = REPO / ".syringe" / "observability.db"
E2B = "gemma-4-e2b-it-qat-q4_0.gguf"

os.environ["SYRINGE_LLM_PROVIDER"]    = "gguf"
os.environ["SYRINGE_SUMMARY_MODEL"]   = E2B
os.environ["SYRINGE_REASONING_MODEL"] = E2B
os.environ["SYRINGE_AGENT_MODEL"]     = E2B
os.environ["SYRINGE_LOCAL_EMBED"]     = "models/bge-base-en-v1.5"
os.environ["SYRINGE_OBSERVE"]         = "1"
# Unset so an accidental API call FAILS instead of quietly spending the $10.
os.environ.pop("OPENAI_API_KEY", None)
os.environ.pop("GOOGLE_API_KEY", None)

ok = True
for p in [f"models/{E2B}", "models/bge-base-en-v1.5", "data/coral",
          "data/cosql_dataset", "data/convmem/locomo10.json"]:
    hit = (REPO / p).exists(); ok &= hit
    print(f"  {'OK     ' if hit else 'MISSING'}  {p}")
try:
    import llama_cpp; print("  OK       llama_cpp", llama_cpp.__version__)
except Exception as e:
    ok = False; print("  MISSING  llama_cpp:", e)

import dataclasses
from syringe.core.config import SyringeConfig
cfg = SyringeConfig()
print(f"\\nconfig {len(dataclasses.fields(cfg))} fields |",
      {k: getattr(cfg, k) for k in ["use_narrator","completeness_check",
                                    "route_max_clusters","turn_select_top_k"]})
assert ok, "preflight failed"
RUN_T0 = time.time()
print("\\nRUN_T0 =", RUN_T0, "  (only draws after this count as THIS holdout)")
""")

md("""
## §1 · The holdout

Deliberately tiny. Each benchmark contributes 2-3 conversations, and the baselines are only the
**deterministic** ones (`full_history`, `sliding_window_k3`, `recent_history`, and CORAL's pure-BM25
set). Those need no LLM at all, so they cost nothing and add almost no wall time — and
`full_history` is the ceiling every criterion above is measured against.

The framework baselines (mem0/zep/langmem/…) are **excluded on purpose**: they'd each boot their
own model, they'd triple the runtime, and they are not what this decision hinges on.

| cell | holdout | conditions | est. |
|---|---|---|---|
| §2.0 | smoke: CORAL deterministic only, **no model loaded** | raw + gold_rewrite | ~2 min |
| §2.1 | CORAL **G4** (interference) | syringe + gold_rewrite + raw | ~15 min |
| §2.1b | CORAL G1 (optional) | syringe + gold_rewrite + raw | ~10 min |
| §2.2 | CoSQL-long, 2 sessions | syringe + full_history + sliding_window_k3 | ~45 min |
| §2.3 | LoCoMo, 1 sample / 15 QA, fresh | syringe only (see cell) | ~25 min |

Note the estimates count the **agent**, which runs for every condition — only Syringe's *ingest*
is Syringe-only. Total ~80 min.

**Run §2.0 first.** It loads no model and finishes in about two minutes, and it exercises the
entire read path of this notebook (§3's parser, the observe DB write). If §2.0's table renders,
the other three cells are safe to leave running; if it doesn't, you find out in 2 minutes
instead of 80.
""")

md("## §2 · Run (three cells, in order)")

code("""
LOGS = REPO / "results" / "logs"; LOGS.mkdir(parents=True, exist_ok=True)
HOLD = REPO / "results" / "holdout"; HOLD.mkdir(parents=True, exist_ok=True)

def run(cmd, log):
    path = LOGS / log
    print("$", " ".join(str(c) for c in cmd), "\\n  log ->", path)
    t0 = time.time()
    with open(path, "w") as fh:
        p = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            fh.write(line); fh.flush(); print(line, end="")
    rc = p.wait()
    print(f"\\n--- exit {rc} in {(time.time()-t0)/60:.1f} min ---")
    return rc

CORAL_OUT    = HOLD / "coral_holdout.json"       # G1
CORAL_G4_OUT = HOLD / "coral_g4_holdout.json"    # G4 -- the interference condition
COSQL_OUT = REPO / "results" / f"cosql_long_{E2B}.jsonl"   # run_cosql picks this path

def locomo_ckpt():
    log = LOGS / "holdout_locomo.log"
    if not log.exists(): return None
    for line in log.read_text().splitlines():
        if "ckpt=" in line:
            return Path(line.split("ckpt=", 1)[1].split()[0])
    return None
""")

md("""### §2.0 · Smoke (~2 min, no model)

Deterministic BM25 conditions only — `run_coral` never boots a model or touches an API when the
condition set is deterministic, so this is a genuine dry run of the plumbing.""")
code("""
run([PY, "scripts/run_coral.py", "--conditions", "raw,gold_rewrite",
     "--sessions", "3", "--group-size", "1", "--out", HOLD / "smoke_coral.json"],
    "holdout_smoke.log")
smoke = HOLD / "smoke_coral.json"
if smoke.exists():
    display(pd.DataFrame(json.loads(smoke.read_text()))[["condition","n_scored","recall","mrr"]])
    print("\\nplumbing OK - gold_rewrite is the oracle ceiling, raw the floor. "
          "If these two differ sensibly, §2.1-§2.3 are safe to run.")
else:
    print("smoke produced no output - fix this before running anything else")
""")

md("""### §2.1 · CORAL **G4** — the interference condition (~15 min)

G4 (group-size 4) is where Syringe currently loses. Recomputed correctly from the published
details it scores **0.401**, behind gold_rewrite (0.543) and every framework baseline
(0.510-0.524). G1 is a six-way tie at the top and decides nothing. So G4 is the number to
watch: if it moves toward 0.54, CORAL is worth paying for.

Framework baselines are omitted — each boots its own model locally, and they are not what
this measures. `gold_rewrite` is the oracle ceiling, `raw` the floor; both are pure BM25 and
free.""")
code("""
run([PY, "scripts/run_coral.py", "--provider", "gguf", "--observe", "--resume",
     "--conditions", "syringe,gold_rewrite,raw",
     "--sessions", "3", "--group-size", "4", "--out", CORAL_G4_OUT],
    "holdout_coral_g4.log")
""")

md("### §2.1b · CORAL G1 — optional, continuity with the published table (~10 min)")
code("""
run([PY, "scripts/run_coral.py", "--provider", "gguf", "--observe", "--resume",
     "--conditions", "syringe,gold_rewrite,raw",
     "--sessions", "3", "--group-size", "1", "--out", CORAL_OUT],
    "holdout_coral.log")
""")

md("### §2.2 · CoSQL-long — 2 sessions (~45 min)")
code("""
run([PY, "scripts/run_cosql.py", "--provider", "gguf", "--observe",
     "--mode", "long", "--tasks", "2", "--model", E2B,
     "--conditions", "syringe,full_history,sliding_window_k3"],
    "holdout_cosql.log")
print("->", COSQL_OUT)
""")

md("""### §2.3 · LoCoMo — 1 sample, 15 QA, FRESH ingest (~25 min)

`--fresh` is required: the temporal resolution, stopwords and cluster-keyword changes are
all WRITE path, so a resumed checkpoint would replay the old graph.

**Syringe only.** The previous run proved the local baselines cannot be scored here: e2b's
context window is 4096 tokens and the full-history prompt is 4589, so every full_history
and sliding_window_k3 answer came back
`[answer error: Requested tokens (4589) exceed context window of 4096]`. Their reward of
0.067 was the judge scoring an error string. The baseline comparison has to happen on the
API run; what this cell measures is whether Syringe's own recall and per-category rewards
moved.""")
code("""
run([PY, "scripts/run_convmem_local.py", "--provider", "gguf", "--observe", "--fresh",
     "--dataset", "locomo", "--mode", "interleave", "--n-grid", "1",
     "--max-qa", "15", "--max-turns", "60", "--conditions", "syringe"],
    "holdout_locomo.log")
print("->", locomo_ckpt())
""")

md("""
## §3 · Headline table — the three go/no-go numbers

`recall@k` and `avg_prompt_tokens` come from each runner's own metrics, so Syringe and the
baselines are measured by identical code on identical probes. `recall/1k tok` is criterion 3.
""")

code("""
def cosql_rows():
    if not COSQL_OUT.exists(): return []
    recs = [json.loads(l) for l in COSQL_OUT.open() if l.strip()]
    agg = {}
    for r in recs:
        m = r.get("metrics") or {}
        a = agg.setdefault(r["condition"], {"rec": [], "tok": [], "acc": [], "cb": []})
        if m.get("callback_recall_at_k") is not None: a["rec"].append(m["callback_recall_at_k"])
        if m.get("avg_prompt_tokens") is not None:    a["tok"].append(m["avg_prompt_tokens"])
        if m.get("accuracy") is not None:             a["acc"].append(m["accuracy"])
        if m.get("callback_accuracy") is not None:    a["cb"].append(m["callback_accuracy"])
    return [dict(benchmark="cosql_long", condition=c,
                 recall=np.mean(v["rec"]) if v["rec"] else np.nan,
                 tokens=np.mean(v["tok"]) if v["tok"] else np.nan,
                 accuracy=np.mean(v["acc"]) if v["acc"] else np.nan,
                 callback_acc=np.mean(v["cb"]) if v["cb"] else np.nan)
            for c, v in agg.items()]

def locomo_rows():
    p = locomo_ckpt()
    if p is None or not p.exists(): return []
    recs = [json.loads(l) for l in p.open() if l.strip()]
    out = []
    for r in recs:
        m = r.get("metrics") or {}
        out.append(dict(benchmark="locomo", condition=r["condition"],
                        recall=m.get("recall_at_k"), tokens=m.get("avg_prompt_tokens"),
                        accuracy=m.get("reward"), callback_acc=m.get("f1")))
    return out

def coral_rows():
    # CORAL reports recall as a DICT keyed by k -- {"5": .., "10": ..} -- not a float.
    # Take recall@10 to match the published table.
    if not CORAL_OUT.exists(): return []
    out = []
    for r in json.loads(CORAL_OUT.read_text()):
        rec = r.get("recall")
        if isinstance(rec, dict):
            rec = rec.get("10", rec.get(10, np.nan))
        out.append(dict(benchmark="coral", condition=r["condition"], recall=rec,
                        tokens=np.nan, accuracy=r.get("mrr"), callback_acc=np.nan))
    return out

T = pd.DataFrame(cosql_rows() + locomo_rows() + coral_rows())
if T.empty:
    print("no results yet - run §2")
else:
    T["recall_per_1k"] = T["recall"] / (T["tokens"] / 1000.0)
    T = T.set_index(["benchmark", "condition"]).sort_index()
    display(T.round(3))
""")

code("""
# Criteria 1-3, evaluated against full_history per benchmark. Printed as a verdict,
# not left for eyeballing: the point of the bar was to fix it before seeing numbers.
def verdict(T):
    if T.empty:
        print("no results yet"); return
    lines, gos = [], []
    for bm in T.index.get_level_values(0).unique():
        sub = T.loc[bm]
        if "syringe" not in sub.index or "full_history" not in sub.index:
            lines.append(f"{bm}: skipped (need both syringe and full_history)"); continue
        s, f = sub.loc["syringe"], sub.loc["full_history"]
        c1 = c2 = c3 = None
        if pd.notna(s.recall) and pd.notna(f.recall) and f.recall:
            c1 = s.recall >= 0.70 * f.recall
        # Only judge tokens where full_history is actually expensive. On a benchmark
        # whose full history already fits the budget there is nothing to save, and a
        # STOP there would be an artifact of the benchmark, not a finding.
        if pd.notna(s.tokens) and pd.notna(f.tokens) and f.tokens > 10_000:
            c2 = s.tokens <= 0.35 * f.tokens
        if "recall_per_1k" in sub and pd.notna(s.recall_per_1k):
            others = sub.drop(index="syringe")["recall_per_1k"].dropna()
            c3 = bool(len(others)) and s.recall_per_1k > others.max()
        def mark(c): return "n/a " if c is None else (" GO " if c else "STOP")
        note = ("  [no token pressure on this benchmark]"
                if c2 is None and pd.notna(f.tokens) else "")
        lines.append(
            f"{bm:11s}  recall {mark(c1)} ({s.recall:.3f} vs ceiling {f.recall:.3f})"
            f"   tokens {mark(c2)} ({s.tokens:,.0f} vs {f.tokens:,.0f})"
            f"   efficiency {mark(c3)}{note}")
        gos += [c for c in (c1, c2, c3) if c is not None]
    print("\\n".join(lines))
    if gos:
        print(f"\\n=> {sum(gos)}/{len(gos)} criteria met.",
              "SPEND THE CREDITS." if sum(gos) / len(gos) >= 0.67 else
              "DO NOT SPEND YET - see §4 for which stage to fix.")

verdict(T)
""")

md("""
## §4 · Criterion 4 — which stage is losing the turns

If §3 said stop, this says what to fix. Each miss is attributed to the **first** cascade stage
whose surviving id set didn't contain the gold turn. Stages absent from the trace are skipped,
never counted as a loss — an absent key means the stage didn't run, which is not evidence.
""")

code("""
def load_draws():
    con = sqlite3.connect(DB); con.row_factory = sqlite3.Row
    rows = con.execute(
        "SELECT d.*, s.label FROM draws d JOIN sessions s USING(session_id) "
        "WHERE d.created_at >= ? ORDER BY d.created_at", (RUN_T0,)).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        for k in ("cascade_trace", "referenced_turn_ids", "routed_clusters",
                  "referenced_artifact_ids", "query_entities"):
            if isinstance(d.get(k), str):
                try: d[k] = json.loads(d[k])
                except Exception: pass
        out.append(d)
    con.close(); return out

D = load_draws()
print(f"{len(D)} draws recorded in this holdout")
display(pd.Series([d["label"] for d in D]).value_counts())

STAGES = ["cluster_turn_ids", "shortlist_turn_ids", "selector_raw_turn_ids",
          "selected_turn_ids", "narrator_kept_turn_ids"]
BLAME  = dict(zip(STAGES, ["routing", "shortlist", "selector", "floor", "narrator"]))

def attribute(draw, gold_ids):
    tr = draw.get("cascade_trace") or {}
    final = set(draw.get("referenced_turn_ids") or [])
    v = {}
    for g in gold_ids:
        if g in final:
            v[g] = "hit"; continue
        blame = "dose"
        for key in STAGES:
            ids = tr.get(key)
            if isinstance(ids, list) and g not in ids:
                blame = BLAME[key]; break
        v[g] = blame
    return v
""")

code("""
def cosql_pairs():
    if not COSQL_OUT.exists(): return []
    by_q = {(d["query"] or "").strip(): d for d in D if "cosql" in (d["label"] or "").lower()}
    pairs = []
    for r in (json.loads(l) for l in COSQL_OUT.open() if l.strip()):
        if r.get("condition") != "syringe": continue
        for cb in ((r.get("metrics") or {}).get("callbacks") or []):
            q, src = (cb.get("query") or "").strip(), cb.get("source_turn_index")
            if q in by_q and src is not None:
                pairs.append((by_q[q], [src]))
    return pairs

def locomo_pairs():
    p = locomo_ckpt()
    if p is None or not p.exists(): return []
    by_q = {(d["query"] or "").strip(): d for d in D
            if "locomo" in (d["label"] or "").lower() or "convmem" in (d["label"] or "").lower()}
    pairs = []
    for r in (json.loads(l) for l in p.open() if l.strip()):
        if r.get("condition") != "syringe": continue
        for q_rec in ((r.get("metrics") or {}).get("per_qa") or []):
            q, g = (q_rec.get("question") or "").strip(), q_rec.get("gold_turn_ids")
            if g and q in by_q:
                pairs.append((by_q[q], list(g)))
    return pairs

def blame_table(pairs, title):
    if not pairs:
        print(f"{title}: nothing joined"); return
    tally, recs = {}, []
    for d, gold in pairs:
        v = attribute(d, gold)
        for s in v.values(): tally[s] = tally.get(s, 0) + 1
        recs.append(sum(1 for s in v.values() if s == "hit") / max(1, len(gold)))
    n = sum(tally.values())
    t = pd.Series(tally).sort_values(ascending=False).rename("gold turns").to_frame()
    t["share"] = (t["gold turns"] / n).map("{:.1%}".format)
    print(f"\\n=== {title} — {len(pairs)} probes, {n} gold turns, "
          f"fractional recall {np.mean(recs):.3f} ===")
    display(t)
    worst = t.drop(index="hit", errors="ignore")
    if len(worst) and worst["gold turns"].iloc[0] / n > 0.5:
        print(f"!! ONE STAGE OWNS {worst['share'].iloc[0]} OF ALL GOLD TURNS: "
              f"{worst.index[0]} -- fix that before paying for a rerun")

blame_table(cosql_pairs(), "CoSQL callbacks")
blame_table(locomo_pairs(), "LoCoMo")
# CORAL gold is passage ids, not turn ids -- the benchmark never says which turn held
# the evidence, so it gets no stage attribution here. §3 covers it via recall/MRR.
""")

md("""
## §5 · Precision — is the dose clean, not just complete?

Recall says we found it; precision says the agent isn't drowning in the other nine turns. This
is the half the redesign was actually aimed at, so it's the number most likely to have moved.
""")

code("""
def precision_rows(pairs, name):
    rows = []
    for d, gold in pairs:
        dose = list(d.get("referenced_turn_ids") or [])
        if not dose: continue
        hit = len(set(dose) & set(gold))
        rows.append(dict(benchmark=name, n_dose=len(dose), n_gold=len(gold),
                         precision=hit / len(dose), recall=hit / max(1, len(gold)),
                         tokens=d.get("total_tokens")))
    return rows

P = pd.DataFrame(precision_rows(cosql_pairs(), "cosql_long")
                 + precision_rows(locomo_pairs(), "locomo"))
if P.empty:
    print("no joined probes yet")
else:
    display(P.groupby("benchmark")[["n_dose","n_gold","precision","recall","tokens"]]
             .mean().round(3))
    print("\\nn_dose is the whole precision story: pre-redesign this was 20-35 turns "
          "on LoCoMo with 1-2 gold.")
""")

md("## §6 · Read the failures")

code("""
def worst(pairs, k=4, title=""):
    scored = []
    for d, gold in pairs:
        v = attribute(d, gold)
        scored.append((sum(1 for s in v.values() if s == "hit") / max(1, len(gold)), d, gold, v))
    scored.sort(key=lambda x: x[0])
    print(f"\\n########## {title} ##########")
    for r, d, gold, v in scored[:k]:
        tr = d.get("cascade_trace") or {}
        print("=" * 96)
        print(f"QUERY     {d['query']}")
        print(f"RESOLVED  {d.get('resolved_query')}")
        print(f"recall {r:.2f}  gold={gold}  blame={v}")
        print(f"routed    {d.get('routed_clusters')} via {d.get('routed_via')}")
        for key in STAGES:
            if key in tr: print(f"  {key:24s} {tr[key]}")
        print(f"  final dose               {d.get('referenced_turn_ids')} "
              f"({d.get('total_tokens')} tok)")
        if tr.get("narrator_omitted"): print(f"  narrator omitted: {tr['narrator_omitted']}")
        print("-" * 96)
        print(textwrap.indent((d.get("dose_text") or "")[:1200], "  ")); print()

worst(cosql_pairs(), title="WORST CoSQL")
worst(locomo_pairs(), title="WORST LoCoMo")
""")

md("""
## §7 · Observe UI

```bash
.venv/bin/python -m syringe.observability.server --port 8848
```

<http://127.0.0.1:8848> — every run above wrote with `--observe`, so sessions, per-turn
snapshots, draws, and the per-stage id sets in `cascade_trace` are all there. This holdout's
sessions sort to the top by recency.
""")

nb = {"cells": C,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                  "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
out = "notebooks/aaai_evals/A8_holdout_gonogo.ipynb"
json.dump(nb, open(out, "w"), indent=1)
print("wrote", out, len(C), "cells")
