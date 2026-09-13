"""Generate notebooks/figures/F3_evidence_and_cost.ipynb.

Two figures, one graph per image, both showing information that is NOT in the
main results table:

  fig_evidence_density   gold evidence delivered per 1k dose tokens
  fig_memory_cost_{cosql,locomo}  memory cost per 1000 turns vs accuracy

    python scripts/build_evidence_figures_notebook.py
"""
from __future__ import annotations

import json
import os

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "notebooks", "figures")


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.strip().splitlines(True)}


def code(t):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": t.strip().splitlines(True)}


C = []
A = C.append

A(md(r"""
# Evidence density & memory cost

Two figures showing what the main results table cannot: **what it costs to reach
those numbers, and how much of the delivered context is actually the evidence
the question needed.**

| figure | claim |
|---|---|
| `fig_evidence_density` | Syringe puts the *right* evidence in the window, not more of it |
| `fig_memory_cost_*` | it reaches higher accuracy at a fraction of the memory cost |

There is one Syringe throughout — the run reported in the main table
(CoSQL exec acc 0.5522, LoCoMo F1 0.4708, mean ids 2.7). Its dose tokens are
read from the observability DB for that same run.

## Where the numbers come from

Baselines write no `draws` rows — a draw is a Syringe dose, so those tables are
empty for every baseline. What all ten conditions *do* write is an
`agent_exchange` span whose `payload_input` is the rendered agent prompt with
the memory injected into it. The **dose** is the injected memory block isolated
from that prompt: the system preamble and the question are excluded, because a
tau2 policy preamble is ~15k chars and would swamp the measurement.

**Only LoCoMo and CoSQL can be measured.** tau2 renders memory into the message
history and its captured prompts are truncated at 20,001 chars with no memory
delimiter; CORAL's payloads are 75-char retrieval stubs. Neither exposes a
separable dose, so neither is charted rather than being approximated.

> Both DBs are opened read-only. Opening them through the normal store triggers
> a migration that writes to the file.
"""))

A(md("## Setup"))
A(code('''
import sys, os, json, glob, re
from pathlib import Path
from collections import defaultdict, Counter
from statistics import mean

REPO = Path("/Users/anilrao/Documents/GitHub/Syringe")
sys.path.insert(0, str(REPO / "paper" / "figures"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from _memory_extract import DB_OLD, DB_NEW, load_exchanges, count_tokens, TOKENIZER
from _figstyle import use_paper_style, save, LabelPlacer, PRETTY, C_OURS, C_BASE, C_MUTED

use_paper_style()
FIGDIR = REPO / "paper" / "figures"
PFR = REPO / "paper_final_results"

def load_multi(p):
    dec, s, i, out = json.JSONDecoder(), Path(p).read_text(), 0, []
    while i < len(s):
        while i < len(s) and s[i] in " \\n\\t\\r":
            i += 1
        if i >= len(s):
            break
        o, i = dec.raw_decode(s, i)
        out.append(o)
    return out

print("tokenizer:", TOKENIZER)
'''))

A(md("""## 1 · Dose size per condition

`DB_NEW` holds the Syringe run the paper reports; `DB_OLD` holds the nine
baselines. Each condition is read from exactly one of them, so there is a single
Syringe row per benchmark.
"""))
A(code('''
rows = []
for src, db in [("baselines", DB_OLD), ("syringe", DB_NEW)]:
    for r in load_exchanges(db):
        is_syr = r["condition"] == "syringe"
        # Syringe comes from the v3 capture, every baseline from the v1 capture.
        if is_syr != (src == "syringe"):
            continue
        rows.append({"benchmark": r["benchmark"], "condition": r["condition"],
                     "tokens": count_tokens(r["memory_text"])})

RAW = pd.DataFrame(rows)
DOSE = (RAW.groupby(["benchmark", "condition"]).tokens
           .agg(["size", "mean"]).rename(columns={"size": "n", "mean": "dose_tokens"})
           .reset_index())
print(DOSE.pivot(index="condition", columns="benchmark", values="dose_tokens")
          .round(0).to_string())
'''))

A(md("""## 2 · Accuracy, and the evidence actually delivered

LoCoMo ships gold evidence labels per question, and every condition records what
it retrieved, so *evidence delivered* is measured against ground truth — it is
the count of gold ids that reached the context, not a regex proxy.
"""))
A(code('''
acc, delivered = {}, {}

for f in sorted((PFR / "locomo_n1").glob("*.json")):
    cond = "syringe" if "syringe" in f.stem else f.stem.replace("baseline_", "")
    pq = load_multi(f)[0]["metrics"]["per_qa"]
    acc[("convmem", cond)] = mean(q.get("f1") or 0.0 for q in pq)
    delivered[cond] = mean(
        len(set(q.get("gold_evidence_ids") or []) &
            set(q.get("retrieved_evidence_ids") or [])) for q in pq)

for f in sorted((PFR / "cosql_long").glob("*.jsonl")):
    cond = "syringe" if "syringe" in f.stem else f.stem.replace("baseline_", "")
    v = [r["metrics"].get("accuracy") or 0.0 for r in load_multi(f) if not r.get("error")]
    if v:
        acc[("cosql", cond)] = mean(v)

D = DOSE.copy()
D["accuracy"] = [acc.get((b, c), np.nan) for b, c in zip(D.benchmark, D.condition)]
D["label"] = D.condition.map(lambda c: PRETTY.get(c, c))
D["is_ours"] = D.condition == "syringe"

# Memory cost: dose tokens are INPUT tokens, billed every turn.
NANO_IN_PER_TOKEN = 0.20 / 1e6
D["usd_per_1k_turns"] = D.dose_tokens * 1000 * NANO_IN_PER_TOKEN

EV = D[D.benchmark == "convmem"].copy()
EV["gold_delivered"] = EV.condition.map(delivered)
EV["gold_per_1k_tok"] = EV.gold_delivered / (EV.dose_tokens / 1000.0)

print(EV[["label", "accuracy", "dose_tokens", "gold_delivered", "gold_per_1k_tok"]]
      .sort_values("gold_per_1k_tok", ascending=False)
      .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
'''))

A(md("""## 3 · Figure — evidence density

How much of the delivered context is the evidence the question actually needed.

Three conditions score exactly zero because they are **not turn-indexed**: mem0,
zep and resum store extracted facts or a running summary and expose no turn ids
at all, so no gold id can be matched. That is a property of those designs, not a
retrieval failure, and they are drawn in grey so the bar is not read as "worse
retrieval".
"""))
A(code('''
g = EV.sort_values("gold_per_1k_tok", ascending=True)
colors = [C_OURS if o else (C_MUTED if v == 0 else C_BASE)
          for o, v in zip(g.is_ours, g.gold_per_1k_tok)]

fig, ax = plt.subplots(figsize=(7.6, 4.8))
y = np.arange(len(g))
ax.barh(y, g.gold_per_1k_tok, height=0.7, color=colors,
        edgecolor="#111111", linewidth=[1.7 if o else 0.6 for o in g.is_ours],
        zorder=3)
ax.set_yticks(y)
ax.set_yticklabels(g.label)
for tick, o in zip(ax.get_yticklabels(), g.is_ours):
    if o:
        tick.set_fontweight("bold")
        tick.set_color(C_OURS)

ax.set_xlabel("Gold evidence items delivered per 1000 dose tokens")
ax.set_title("Evidence Density (LoCoMo)", fontweight="bold", pad=11)
ax.grid(axis="y", visible=False)
ax.set_xlim(0, g.gold_per_1k_tok.max() * 1.12)

fig.tight_layout()
save(fig, str(FIGDIR / "fig_evidence_density"))
plt.show()
'''))

A(md("""## 4 · Figure — memory cost

The dose is input tokens, re-sent every turn, so it is a recurring bill. Cost is
priced at the run's own model rate (`gpt-5.4-nano`, $0.20/1M input tokens) for
1000 turns.

Plotted against accuracy rather than alone: cost by itself would reward a system
that injects nothing. **Up and to the left is better** — higher accuracy, lower
bill. Log x-axis because the conditions span two orders of magnitude.

One figure per benchmark, since the paper places them individually.
"""))
A(code('''
for b, ylab, name in [("cosql", "CoSQL execution accuracy", "fig_memory_cost_cosql"),
                      ("convmem", "LoCoMo F1", "fig_memory_cost_locomo")]:
    sub = D[(D.benchmark == b) & D.accuracy.notna()]
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ax.set_xscale("log")
    ax.set_xlim(sub.usd_per_1k_turns.min() * 0.42, sub.usd_per_1k_turns.max() * 2.8)
    pad = (sub.accuracy.max() - sub.accuracy.min()) * 0.24
    ax.set_ylim(sub.accuracy.min() - pad, sub.accuracy.max() + pad)

    lp = LabelPlacer(ax)
    lp.reserve_markers(sub.usd_per_1k_turns.values, sub.accuracy.values)
    # Crowded points first, so a dense cluster resolves before the roomy points
    # consume the free space around it.
    px = np.array([lp._display(x, y) for x, y in zip(sub.usd_per_1k_turns, sub.accuracy)])
    dd = np.hypot(px[:, None, 0] - px[None, :, 0], px[:, None, 1] - px[None, :, 1])
    sub2 = sub.assign(crowding=(dd < 90).sum(axis=1))

    for _, r in sub2.sort_values(["crowding", "is_ours"], ascending=[False, False]).iterrows():
        ax.scatter(r.usd_per_1k_turns, r.accuracy,
                   s=340 if r.is_ours else 120,
                   marker="*" if r.is_ours else "o",
                   c=C_OURS if r.is_ours else C_BASE,
                   edgecolor="#111111", linewidth=1.5 if r.is_ours else 0.7,
                   zorder=6 if r.is_ours else 4)
        lp.add(r.usd_per_1k_turns, r.accuracy, r.label,
               fontsize=10.4 if r.is_ours else 8.8,
               color=C_OURS if r.is_ours else "#3d3d3d",
               weight="bold" if r.is_ours else "normal")

    ax.set_xlabel("Memory cost per 1000 turns (USD)")
    ax.set_ylabel(ylab)
    ax.set_title("CoSQL" if b == "cosql" else "LoCoMo", fontweight="bold", pad=11)
    fig.tight_layout()
    save(fig, str(FIGDIR / name))
    plt.show()
'''))

A(md("## 5 · Export"))
A(code('''
out = {
    "tokenizer": TOKENIZER,
    "price_per_input_token_usd": NANO_IN_PER_TOKEN,
    "note": ("Dose = the injected memory block only, isolated from the rendered agent "
             "prompt (system preamble and question excluded). tau2 and CORAL are not "
             "measurable: tau2 renders memory into message history and its captured "
             "prompts are truncated at 20001 chars with no delimiter; CORAL payloads "
             "are 75-char retrieval stubs."),
    "zero_evidence_conditions": ("mem0, zep and resum are not turn-indexed and expose "
                                 "no turn ids, so no gold id can be matched. This is a "
                                 "property of those designs, not a retrieval failure."),
    "cost_and_accuracy": json.loads(D.to_json(orient="records")),
    "evidence_density": json.loads(EV.to_json(orient="records")),
}
p = FIGDIR / "evidence_cost_data.json"
p.write_text(json.dumps(out, indent=1))
print("wrote", p)

for f in ["fig_evidence_density", "fig_memory_cost_cosql",
          "fig_memory_cost_locomo"]:
    for ext in ("pdf", "png"):
        q = FIGDIR / f"{f}.{ext}"
        if q.exists():
            print(f"  {q.name:<32} {q.stat().st_size/1024:>7.0f} KB")
'''))

nb = {"cells": C,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                  "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
os.makedirs(OUT_DIR, exist_ok=True)
path = os.path.join(OUT_DIR, "F3_evidence_and_cost.ipynb")
with open(path, "w") as f:
    json.dump(nb, f, indent=1)
print("wrote", path)
