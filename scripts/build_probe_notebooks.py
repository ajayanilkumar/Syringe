"""Generate B6_coral_syringe.ipynb and B7_locomo_syringe.ipynb."""
import json

RUNNER = "scripts/run_syringe_probe.py"


def nb(cells):
    return {"cells": cells,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                        "name": "python3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def md(s):
    return {"cell_type": "markdown", "metadata": {},
            "source": s.strip("\n").splitlines(keepends=True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(keepends=True)}


SETUP = '''
import os, sys, json, subprocess, time
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path.cwd()
while not (REPO / "syringe").is_dir() and REPO != REPO.parent:
    REPO = REPO.parent
os.chdir(REPO); sys.path.insert(0, str(REPO))
PY = str(REPO / ".venv" / "bin" / "python")

RUN_DIR = REPO / "results" / "probe" / RUN_NAME
RUN_DIR.mkdir(parents=True, exist_ok=True)
print("run dir:", RUN_DIR)

def run(cmd):
    """Stream the runner. SAFE TO INTERRUPT: the kernel-stop propagates, the
    runner catches it, flushes spend, and exits. Re-running this cell resumes."""
    print("$", " ".join(str(c) for c in cmd), flush=True)
    p = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, bufsize=1)
    try:
        for line in p.stdout:
            print(line, end="")
    except KeyboardInterrupt:
        p.terminate(); print("\\n[interrupted - progress is on disk, re-run to resume]")
    return p.wait()

def probes():
    f = RUN_DIR / "probes.jsonl"
    if not f.exists():
        print("no probes yet"); return pd.DataFrame()
    return pd.DataFrame([json.loads(l) for l in f.open() if l.strip()])

def spend():
    f = RUN_DIR / "spend.json"
    return json.load(f.open()) if f.exists() else {"usd": 0, "calls": 0}
'''

STATE = '''
d = spend()
print(f"spend so far: ${d.get('usd', 0):.4f}  ({d.get('calls', 0)} calls)")
P = probes()
print(f"probes scored: {len(P)}")
for f in sorted(RUN_DIR.glob("*")):
    print(f"  {f.name:24s} {f.stat().st_size:>10,d} bytes")
'''

# --------------------------------------------------------------------------- #
# B6 - CORAL
# --------------------------------------------------------------------------- #
coral = [
    md("""
# B6 · CORAL G4 — Syringe only, resumable

Syringe alone on the **interference** condition (group-size 4). This is where Syringe was
weakest: recomputed correctly from the published details it scores **0.401** against
gold_rewrite's 0.543.

**The narrator is OFF for CORAL, deliberately.** CORAL never renders the dose — it builds a
BM25 query from `route_trace` only (`resolved_query + query_entities + cluster_entities`). A
narrator call here produces text nothing reads, so it is a paid call for nothing. What CORAL
measures is the **routing tier**: resolution, cluster choice, and cluster entities.

## Pause and resume

Every probe is appended to `probes.jsonl` with `fsync` the moment it is scored, and the graph
is snapshotted every `--graph-every` turns. **Interrupt the kernel whenever you like** — re-run
the same cell and it picks up from the last completed probe. Nothing is recomputed.
"""),
    md("## §0 · Setup"),
    code('RUN_NAME = "coral_g4_v1"      # change this to start a clean run\n' + SETUP),
    md("""## §1 · Run

`--cap-usd` is a hard kill-switch read from the API's own token `usage`, not an estimate. The
run pauses cleanly when it trips and everything scored so far is on disk.
"""),
    code(f'''
run([PY, "{RUNNER}", "--dataset", "coral",
     "--run-dir", RUN_DIR,
     "--provider", "openai", "--model", "gpt-5.4-nano",
     "--samples", 3,             # interleaved sessions
     "--group-size", 4,          # G4 = the interference condition
     "--budget", 2000,           # context budget (tokens)
     "--cap-usd", 0.60,
     "--graph-every", 10])
'''),
    md("## §2 · State — safe to run any time, including mid-run from another kernel"),
    code(STATE),
    md("""## §3 · Scores

Recall is **fractional** — `|gold ∩ top_k| / |gold|` — the same rule every published CORAL
condition uses. Do not compare against a binary hit@k number.
"""),
    code('''
P = probes()
if len(P):
    r = pd.DataFrame(list(P["recall_at"]))
    r.columns = [f"r@{c}" for c in r.columns]
    out = pd.concat([P[["sample"]], r], axis=1)
    print(f"n = {len(P)} scored turns")
    display(out.drop(columns="sample").mean().round(3).to_frame("syringe"))
    mrr = np.mean([1.0 / x if x else 0.0 for x in P["rank"].fillna(0)])
    print(f"MRR = {mrr:.3f}")
    print("\\npublished CORAL_G4 for reference (n=3778, fractional):")
    for c, v in [("gold_rewrite", .543), ("langmem", .524), ("amem", .521),
                 ("mem0", .514), ("resum", .512), ("llamaindex", .510),
                 ("syringe (corrected)", .401), ("zep", .359), ("raw", .319)]:
        print(f"  {c:22s} r@10={v:.3f}")
    print("\\nNOTE: those are a DIFFERENT, larger sample. Compare shape, not absolutes -\\n"
          "the honest comparator is a gold_rewrite run over these same sessions.")
'''),
    md("""## §4 · Where the query goes wrong

CORAL's whole task is turning `"What are some significant works of his career?"` into a
self-contained query. These are the probes where the gold passage ranked worst — read
`resolved_query` against `gold_rewrite` (the oracle) to see what the resolution missed.
"""),
    code('''
P = probes()
if len(P):
    P["r10"] = [x["10"] if isinstance(x, dict) else np.nan for x in P["recall_at"]]
    worst = P.sort_values("r10").head(6)
    for _, row in worst.iterrows():
        print("=" * 100)
        print(f"r@10={row['r10']:.2f}  rank={row['rank']}  clusters={row['routed_clusters']}")
        print(f"QUESTION   {row['question']}")
        print(f"RESOLVED   {row['resolved_query']}")
        print(f"ORACLE     {row['gold_rewrite']}")
        print(f"ENTITIES   {row['query_entities']}")
        print(f"CLUSTER-E  {row['cluster_entities']}")
        print(f"BM25 QUERY {row['bm25_query'][:300]}")
'''),
    md("## §5 · Export for the paper"),
    code('''
P = probes()
if len(P):
    out = REPO / "results" / "probe" / f"{RUN_NAME}_summary.json"
    r = pd.DataFrame(list(P["recall_at"]))
    json.dump({"condition": "syringe", "n_scored": len(P),
               "recall": {k: float(r[k].mean()) for k in r.columns},
               "mrr": float(np.mean([1.0 / x if x else 0.0 for x in P["rank"].fillna(0)])),
               "run_dir": str(RUN_DIR),
               "manifest": json.load((RUN_DIR / "manifest.json").open())},
              out.open("w"), indent=2, default=str)
    print("wrote", out)
'''),
]

# --------------------------------------------------------------------------- #
# B7 - LoCoMo
# --------------------------------------------------------------------------- #
locomo = [
    md("""
# B7 · LoCoMo — Syringe only, resumable

Syringe alone on interleaved LoCoMo. The narrator **is** on here: LoCoMo renders the dose and
the agent answers from it, so narration is the product.

Per-category standing from the last local run — `multi_hop` and `temporal` are the weak ones:

| category | recall | reward |
|---|---|---|
| single_hop | 1.00 | 1.00 |
| open_domain | 1.00 | 0.33 |
| temporal | 0.67 | 0.00 |
| **multi_hop** | **0.17** | **0.00** |

## Pause and resume

Ingest is the expensive half and it is checkpointed every `--graph-every` turns to a serialized
graph; probes append to `probes.jsonl` with `fsync` as each is scored. **Interrupt whenever** —
re-running the cell resumes from the last snapshot and skips every finished probe.
"""),
    md("## §0 · Setup"),
    code('RUN_NAME = "locomo_v1"      # change this to start a clean run\n' + SETUP),
    md("""## §1 · Run

Leave `--categories` empty for all five, or set it to `multi_hop,temporal` to spend only on the
weak ones.
"""),
    code(f'''
run([PY, "{RUNNER}", "--dataset", "locomo",
     "--run-dir", RUN_DIR,
     "--provider", "openai", "--model", "gpt-5.4-nano",
     "--samples", 2,             # conversations
     "--turns", 60,              # turns ingested per conversation
     "--qa", 15,                 # probes per conversation
     "--categories", "",         # "" = all; or "multi_hop,temporal"
     "--budget", 3000,
     "--cap-usd", 0.60,
     "--graph-every", 10])
'''),
    md("## §2 · State — safe to run any time, including mid-run from another kernel"),
    code(STATE),
    md("""## §3 · Scores by category

`recall` is fractional over gold evidence turns that were actually ingestible; `precision` is
the share of the dose that is gold, which is the number the redesign was aimed at.
"""),
    code('''
P = probes()
if len(P):
    g = P.groupby("category").agg(n=("recall", "size"), recall=("recall", "mean"),
                                  precision=("precision", "mean"),
                                  tokens=("tokens", "mean"),
                                  dose_turns=("dose_turns", lambda s: np.mean([len(x) for x in s])))
    display(g.round(3))
    print(f"\\noverall recall {P['recall'].mean():.3f} | precision {P['precision'].mean():.3f} "
          f"| {P['tokens'].mean():.0f} tokens/dose")
'''),
    md("""## §4 · Read the misses

The narrator's summary is the answer the dose hands the agent, so compare it against
`gold_answer` directly — a probe can have recall 1.0 and still answer wrong (that is a narration
bug), or recall 0.0 and answer right (the fact was in another turn).
"""),
    code('''
P = probes()
if len(P):
    for _, row in P.sort_values("recall").head(8).iterrows():
        print("=" * 100)
        print(f"[{row['category']}] recall={row['recall']:.2f} precision={row['precision']:.2f} "
              f"tok={row['tokens']}")
        print(f"Q          {row['question']}")
        print(f"GOLD       {row['gold_answer']}")
        print(f"NARRATOR   {str(row['narrator_summary'])[:400]}")
        print(f"gold turns {row['gold_turns']}  dose {row['dose_turns']}  "
              f"clusters {row['routed_clusters']}")
        tr = row.get("cascade_trace") or {}
        for k in ("cluster_turn_ids", "shortlist_turn_ids", "selector_raw_turn_ids",
                  "selected_turn_ids", "narrator_kept_turn_ids", "narrator_dropped_turn_ids"):
            if isinstance(tr, dict) and k in tr:
                print(f"  {k:26s} {tr[k]}")
'''),
    md("""## §5 · Stage attribution

Which stage lost each gold turn. Stages missing from the trace are skipped, never counted as a
loss — an absent key means the stage did not run, which is not evidence that it dropped
anything.
"""),
    code('''
STAGES = [("cluster_turn_ids", "routing"), ("shortlist_turn_ids", "shortlist"),
          ("selector_raw_turn_ids", "selector"), ("narrator_kept_turn_ids", "narrator")]
P = probes()
tally = {}
for _, row in P.iterrows():
    tr = row.get("cascade_trace") or {}
    dose = set(row["dose_turns"] or [])
    for g in (row["gold_turns"] or []):
        if g in dose:
            tally["hit"] = tally.get("hit", 0) + 1; continue
        blame = "dose"
        for key, name in STAGES:
            ids = tr.get(key) if isinstance(tr, dict) else None
            if isinstance(ids, list) and g not in ids:
                blame = name; break
        tally[blame] = tally.get(blame, 0) + 1
if tally:
    n = sum(tally.values())
    t = pd.Series(tally).sort_values(ascending=False).to_frame("gold turns")
    t["share"] = (t["gold turns"] / n).map("{:.1%}".format)
    display(t)
'''),
    md("## §6 · Export for the paper"),
    code('''
P = probes()
if len(P):
    out = REPO / "results" / "probe" / f"{RUN_NAME}_summary.json"
    g = P.groupby("category").agg(n=("recall", "size"), recall=("recall", "mean"),
                                  precision=("precision", "mean"), tokens=("tokens", "mean"))
    json.dump({"condition": "syringe", "n_probes": len(P),
               "overall": {"recall": float(P["recall"].mean()),
                           "precision": float(P["precision"].mean()),
                           "avg_tokens": float(P["tokens"].mean())},
               "by_category": json.loads(g.to_json(orient="index")),
               "run_dir": str(RUN_DIR),
               "manifest": json.load((RUN_DIR / "manifest.json").open())},
              out.open("w"), indent=2, default=str)
    print("wrote", out)
'''),
]

for name, cells in [("B6_coral_syringe", coral), ("B7_locomo_syringe", locomo)]:
    path = f"notebooks/aaai_evals/{name}.ipynb"
    json.dump(nb(cells), open(path, "w"), indent=1)
    print("wrote", path, len(cells), "cells")
