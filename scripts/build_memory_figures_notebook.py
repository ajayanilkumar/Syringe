"""Generate notebooks/figures/F1_memory_efficiency.ipynb.

Five paper figures, ONE GRAPH PER IMAGE:

  fig_memory_efficiency_locomo   accuracy vs memory tokens (LoCoMo)
  fig_memory_efficiency_cosql    accuracy vs memory tokens (CoSQL)
  fig_evidence_precision         gold evidence per 100 retrieved
  fig_evidence_recall_cost       recall vs the tokens spent achieving it
  fig_tau2_failure               tau2 failure rate vs graded env-assertion credit

    python scripts/build_memory_figures_notebook.py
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
# Paper figures — memory efficiency, evidence fidelity, failure profile

**One graph per image.** Each figure is written as its own `.pdf` + `.png` so it
can be placed independently in the paper; nothing here is a multi-panel composite.

| file | what it shows |
|---|---|
| `fig_memory_efficiency_locomo` | LoCoMo F1 against memory tokens per turn |
| `fig_memory_efficiency_cosql` | CoSQL accuracy against memory tokens per turn |
| `fig_evidence_precision` | gold evidence items per 100 retrieved — signal-to-noise |
| `fig_evidence_recall_cost` | gold-evidence recall against the tokens spent on it |
| `fig_tau2_failure` | $\tau^2$ failure rate against graded env-assertion credit |

## Where the numbers come from

Baselines write **no `draws` rows** — a draw is a Syringe dose, so the cascade
tables are empty for every baseline. What all ten conditions *do* write is an
`agent_exchange` span whose `payload_input` is the fully-rendered agent prompt
with the memory injected into it. That is the only place the conditions are
directly comparable, so it is the source for the token counts.

* **OLD db** (`.syringe/observability.db`) — the nine baselines + Syringe v1
* **NEW db** (`runs/v3/syringe_home/observability.db`) — Syringe v3
* **`paper_final_results/`** — accuracies, recomputed from per-unit records

> **Read-only.** Both DBs are opened `mode=ro`; opening them through the normal
> store triggers a migration that **writes** to the file.

## Two things that are deliberately excluded

**tau2 and CORAL carry no separable memory slot.** tau2 renders memory into the
message history and CORAL's `agent_exchange` payloads are 75-char retrieval
stubs, so neither can be split into "memory" vs "preamble". They are absent from
the token figures rather than approximated with a made-up boundary. tau2 still
appears in `fig_tau2_failure`, which needs no token split.

**Label placement is solved, not hand-tuned.** `_figstyle.LabelPlacer` places
each label at the first candidate offset that clears every label already drawn,
working in display space because the axes are log-scaled. Several conditions sit
almost on top of each other (tau2's amem and resum are identical to 4dp), which
is what produced overlapping text in the earlier drafts.
"""))

A(md("## Setup"))
A(code('''
import sys, os, json, glob
from pathlib import Path

REPO = Path("/Users/anilrao/Documents/GitHub/Syringe")
sys.path.insert(0, str(REPO / "paper" / "figures"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from _memory_extract import (DB_OLD, DB_NEW, load_exchanges, count_tokens,
                             TOKENIZER, CONDITIONS)
from _figstyle import (use_paper_style, save, LabelPlacer, PRETTY, BENCH,
                       C_OURS, C_OURS_SOFT, C_BASE, C_BASE_LIGHT, C_MUTED)

use_paper_style()
FIGDIR = REPO / "paper" / "figures"
PFR = REPO / "paper_final_results"

print("tokenizer:", TOKENIZER)
print("OLD db   :", "OK" if os.path.exists(DB_OLD) else "MISSING")
print("NEW db   :", "OK" if os.path.exists(DB_NEW) else "MISSING")

def load_multi(p):
    """Read a file holding one or more concatenated JSON documents."""
    dec, s, i, out = json.JSONDecoder(), Path(p).read_text(), 0, []
    while i < len(s):
        while i < len(s) and s[i] in " \\n\\t\\r":
            i += 1
        if i >= len(s):
            break
        o, i = dec.raw_decode(s, i)
        out.append(o)
    return out
'''))

A(md("""## 1 · Memory tokens per condition

One row per `agent_exchange` that carries an isolable memory block. This is the
slow step (it scans ~140k spans); everything downstream is cached off `RAW`.
"""))
A(code('''
rows = []
for src, db in [("v1", DB_OLD), ("v3", DB_NEW)]:
    for r in load_exchanges(db):
        r["src"] = src
        r["mem_tokens"] = count_tokens(r["memory_text"])
        rows.append(r)

RAW = pd.DataFrame(rows)
# The v3 rerun only covers Syringe; any other condition in the NEW db is stale.
RAW = RAW[~((RAW.src == "v3") & (RAW.condition != "syringe"))]

print(f"{len(RAW):,} exchanges with an isolable memory block\\n")
print(RAW.groupby(["benchmark", "src", "condition"])
         .agg(n=("mem_tokens", "size"), mem_tok=("mem_tokens", "mean"))
         .round(0).astype(int).to_string())
'''))

A(md("""## 2 · Attach accuracy

Accuracy comes from the scored result files, recomputed from per-unit records
rather than read from a stored aggregate. Syringe is reported at **v3** — the
number the paper reports — with its token cost taken from the NEW db, so both
axes describe the same build. Its v1 point is kept to show the efficiency gain.
"""))
A(code('''
acc = {}

# LoCoMo: F1, recomputed from per_qa.
for f in (PFR / "locomo_n1").glob("*.json"):
    cond = "syringe" if "syringe" in f.stem else f.stem.replace("baseline_", "")
    pq = load_multi(f)[0]["metrics"]["per_qa"]
    acc[("convmem", cond)] = float(np.mean([q.get("f1") or 0.0 for q in pq]))

# CoSQL-Long: execution accuracy over dialogues.
for f in (PFR / "cosql_long").glob("*.jsonl"):
    cond = "syringe" if "syringe" in f.stem else f.stem.replace("baseline_", "")
    a = [r["metrics"].get("accuracy") or 0.0 for r in load_multi(f) if not r.get("error")]
    if a:
        acc[("cosql", cond)] = float(np.mean(a))

METRIC = {"convmem": "LoCoMo F1", "cosql": "CoSQL execution accuracy"}

recs = []
for (b, src, c), g in RAW.groupby(["benchmark", "src", "condition"]):
    if (b, c) not in acc:
        continue
    recs.append({"benchmark": b, "condition": c, "src": src,
                 "label": PRETTY.get(c, c), "mem_tokens": g.mem_tokens.mean(),
                 "accuracy": acc[(b, c)], "n": len(g), "is_ours": c == "syringe"})
ALL = pd.DataFrame(recs)

# One Syringe row per benchmark: v3 where present. v1 is charted as a ghost.
keep = []
for b, g in ALL.groupby("benchmark"):
    syr = g[g.condition == "syringe"]
    keep.append(g[g.condition != "syringe"])
    keep.append(syr[syr.src == "v3"] if (syr.src == "v3").any() else syr)
EFF = pd.concat(keep, ignore_index=True)
EFF["acc_per_1k"] = EFF.accuracy / (EFF.mem_tokens / 1000.0)

for b, g in EFF.groupby("benchmark"):
    print(f"--- {BENCH.get(b, b)} ---")
    print(g[["label", "mem_tokens", "accuracy", "acc_per_1k", "n"]]
          .sort_values("acc_per_1k", ascending=False)
          .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print()
'''))

A(md("""## 3 · Efficiency frontier — one figure per benchmark

A scatter rather than a bar chart: the trade-off is two-dimensional, and
collapsing it to a single accuracy-per-token ratio would hide *where* on the
curve each system sits (ReSum has a high ratio because it spends almost
nothing, not because it is accurate).

**Up and to the left is better.** The dashed curves are constant
accuracy-per-token; a system on a higher curve is strictly more efficient.
"""))
A(code('''
def efficiency_figure(bench, out_name, annotate_gain=True):
    g = EFF[EFF.benchmark == bench]
    if g.empty:
        print(f"no data for {bench}")
        return

    fig, ax = plt.subplots(figsize=(7.4, 5.4))

    # Iso-efficiency curves, drawn first so marks sit on top of them.
    xs = np.geomspace(g.mem_tokens.min() * 0.5, g.mem_tokens.max() * 2.2, 200)
    for k in np.percentile(g.acc_per_1k, [20, 45, 70, 95]):
        ax.plot(xs, k * xs / 1000.0, ls=(0, (3, 4)), lw=0.8,
                color="#cfcfcf", zorder=1)

    ax.set_xscale("log")
    ax.set_xlim(g.mem_tokens.min() * 0.42, g.mem_tokens.max() * 2.6)
    pad = (g.accuracy.max() - g.accuracy.min()) * 0.30 or 0.05
    ax.set_ylim(g.accuracy.min() - pad, g.accuracy.max() + pad * 1.25)

    lp = LabelPlacer(ax)
    lp.reserve_markers(g.mem_tokens.values, g.accuracy.values)

    # Draw the v1 -> v3 arrow BEFORE any labels and reserve the corridor it
    # occupies, so no label is later placed on top of it. Placing labels first
    # is what put "Syringe" across the arrow shaft in the earlier draft.
    src = RAW[(RAW.benchmark == bench) & (RAW.condition == "syringe")]
    has_gain = annotate_gain and set(src.src) >= {"v1", "v3"}
    if has_gain:
        x1 = src[src.src == "v1"].mem_tokens.mean()
        x3 = src[src.src == "v3"].mem_tokens.mean()
        y = acc[(bench, "syringe")]
        ax.scatter([x1], [y], s=190, marker="*", c=C_OURS_SOFT,
                   edgecolor="#555555", linewidth=0.8, zorder=5)
        ax.annotate("", xy=(x3, y), xytext=(x1, y),
                    arrowprops=dict(arrowstyle="-|>", color=C_OURS, lw=1.7,
                                    ls="--", alpha=0.9, shrinkA=8, shrinkB=13),
                    zorder=5)
        px3, py = lp._display(x3, y)
        px1, _ = lp._display(x1, y)
        lp.reserve(min(px1, px3) - 4, py - 11, max(px1, px3) + 4, py + 11)


    # Crowded points first, so a dense cluster resolves before the roomy
    # points consume the free space around it.
    _px = np.array([lp._display(a, b) for a, b in zip(g.mem_tokens, g.accuracy)])
    _d = np.hypot(_px[:, None, 0] - _px[None, :, 0], _px[:, None, 1] - _px[None, :, 1])
    g = g.assign(crowding=(_d < 90).sum(axis=1))
    for _, r in g.sort_values(["crowding", "is_ours"],
                              ascending=[False, False]).iterrows():
        ours = r.is_ours
        ax.scatter(r.mem_tokens, r.accuracy,
                   s=320 if ours else 120,
                   marker="*" if ours else "o",
                   c=C_OURS if ours else C_BASE,
                   edgecolor="#222222", linewidth=1.5 if ours else 0.7,
                   zorder=6 if ours else 4)
        # "ours" prefers below-left: the arrow always runs to its right.
        lp.add(r.mem_tokens, r.accuracy, r.label,
               fontsize=10.5 if ours else 8.8,
               color=C_OURS if ours else "#3d3d3d",
               weight="bold" if ours else "normal",
               prefer=[(0, -20, "center", "top")] if ours else None)

    if has_gain:
        lp.add(x1, y, "Syringe (v1)", fontsize=8.8, color="#8a6a63",
               prefer=[(0, -19, "center", "top")])

    ax.set_xlabel("Memory tokens injected per turn   (log scale)")
    ax.set_ylabel(METRIC.get(bench, "accuracy"))
    ax.set_title(f"{BENCH.get(bench, bench)}",
                 fontweight="bold", pad=12)
    fig.tight_layout()
    save(fig, str(FIGDIR / out_name))
    plt.show()

efficiency_figure("convmem", "fig_memory_efficiency_locomo")
'''))

A(code('''
efficiency_figure("cosql", "fig_memory_efficiency_cosql")
'''))

A(md("""## 4 · Evidence fidelity

LoCoMo ships gold evidence labels per question (`gold_evidence_ids`) and every
condition records what it retrieved (`retrieved_evidence_ids`), so this is
measured against ground truth — no regex proxies, no LLM judging.

Recall on its own is not a result here: `full_history` and `sliding_window`
score a trivial **1.000** by injecting all 419 turns, and `mem0` / `zep` /
`resum` score **0.000** because they are not turn-indexed and expose no ids.
Both regimes are marked rather than silently ranked.
"""))
A(code('''
ev = []
for f in sorted((PFR / "locomo_n1").glob("*.json")):
    cond = "syringe" if "syringe" in f.stem else f.stem.replace("baseline_", "")
    pq = load_multi(f)[0]["metrics"]["per_qa"]

    rec, prec, nret = [], [], []
    for q in pq:
        gold = set(q.get("gold_evidence_ids") or [])
        got = q.get("retrieved_evidence_ids") or []
        nret.append(len(got))
        if q.get("recall_at_k") is not None:
            rec.append(q["recall_at_k"])
        if got:
            prec.append(len(gold & set(got)) / len(got))

    mean_ret = float(np.mean(nret))
    regime = ("not turn-indexed" if mean_ret == 0 else
              "full context" if mean_ret > 200 else "selective")

    ev.append({"condition": cond, "label": PRETTY.get(cond, cond),
               "recall": float(np.mean(rec)) if rec else 0.0,
               "precision": float(np.mean(prec)) if prec else 0.0,
               "retrieved_ids": mean_ret, "regime": regime,
               "is_ours": cond == "syringe"})

EV = pd.DataFrame(ev)
tok = (RAW[RAW.benchmark == "convmem"]
       .assign(pick=lambda d: np.where(d.condition == "syringe", d.src == "v3", True))
       .query("pick").groupby("condition").mem_tokens.mean())
EV["mem_tokens"] = EV.condition.map(tok)
EV["gold_per_100"] = EV.precision * 100

print(EV[["label", "regime", "mem_tokens", "retrieved_ids", "recall",
          "gold_per_100"]]
      .sort_values("gold_per_100", ascending=False)
      .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
'''))

A(md("### 4a · Signal-to-noise in the retrieved context"))
A(code('''
g = EV[EV.precision > 0].sort_values("gold_per_100")

fig, ax = plt.subplots(figsize=(7.8, 4.6))
colors = [C_OURS if o else (C_MUTED if r != "selective" else C_BASE)
          for o, r in zip(g.is_ours, g.regime)]
y = np.arange(len(g))
ax.barh(y, g.gold_per_100, height=0.68, color=colors, edgecolor="#222222",
        linewidth=[1.6 if o else 0.6 for o in g.is_ours], zorder=3)

for yi, v, o in zip(y, g.gold_per_100, g.is_ours):
    ax.annotate(f"{v:.1f}", (v, yi), xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=9.5 if o else 8.8,
                fontweight="bold" if o else "normal",
                color=C_OURS if o else "#3d3d3d")

ax.set_yticks(y)
ax.set_yticklabels(list(g.label), fontsize=9.4)
for tick, o in zip(ax.get_yticklabels(), g.is_ours):
    if o:
        tick.set_fontweight("bold")
        tick.set_color(C_OURS)

ax.set_xscale("log")
ax.set_xlim(g.gold_per_100.min() * 0.55, g.gold_per_100.max() * 2.6)
ax.set_xlabel("Gold evidence items per 100 retrieved   (log scale)")
ax.set_title("Gold Evidence Precision", fontweight="bold", pad=12)
ax.grid(axis="y", visible=False)

fig.tight_layout()
save(fig, str(FIGDIR / "fig_evidence_precision"))
plt.show()
'''))

A(md("### 4b · Recall against the cost of achieving it"))
A(code('''
fig, ax = plt.subplots(figsize=(7.4, 5.2))

ax.set_xscale("log")
# Generous margins: the degenerate conditions sit AT recall 0 and 1.0 and carry
# two-line labels, which need room below/above the data or they run off-axis.
ax.set_xlim(EV.mem_tokens.min() * 0.13, EV.mem_tokens.max() * 4.2)
ax.set_ylim(-0.34, 1.30)

# Band marking the regime where recall is 1.0 purely by construction.
ax.axhspan(0.965, 1.035, color="#f0f0f0", zorder=0)

lp = LabelPlacer(ax)
lp.reserve_markers(EV.mem_tokens.values, EV.recall.values)

# Crowded points first (see the tau2 figure for why).
_px = np.array([lp._display(a, b) for a, b in zip(EV.mem_tokens, EV.recall)])
_d = np.hypot(_px[:, None, 0] - _px[None, :, 0], _px[:, None, 1] - _px[None, :, 1])
EV = EV.assign(crowding=(_d < 90).sum(axis=1))
order = EV.sort_values(["crowding", "is_ours"], ascending=[False, False])
for _, r in order.iterrows():
    deg = r.regime != "selective"
    ax.scatter(r.mem_tokens, r.recall,
               s=340 if r.is_ours else 120,
               marker="*" if r.is_ours else ("s" if deg else "o"),
               c=C_OURS if r.is_ours else (C_MUTED if deg else C_BASE),
               edgecolor="#222222", linewidth=1.6 if r.is_ours else 0.7,
               zorder=6 if r.is_ours else 4)
    lp.add(r.mem_tokens, r.recall, r.label,
           fontsize=10.5 if r.is_ours else 8.6,
           color=C_OURS if r.is_ours else ("#8a8a8a" if deg else "#3d3d3d"),
           weight="bold" if r.is_ours else "normal")

ax.set_xlabel("Memory tokens injected per turn   (log scale)")
ax.set_ylabel("Gold evidence recall@k")
ax.set_title("Recall vs. Memory Cost", fontweight="bold", pad=12)

fig.tight_layout()
save(fig, str(FIGDIR / "fig_evidence_recall_cost"))
plt.show()
'''))

A(md(r"""## 5 · $\tau^2$ failure profile

$\tau^2$ scores a task all-or-nothing: **every** environment assertion must hold,
so a run that satisfies five of six earns exactly nothing. This figure separates
the two quantities:

* **x — graded credit:** the fraction of individual env assertions satisfied,
  averaged over 114 tasks. This is partial progress.
* **y — failure rate:** $1 - \text{pass@1}$ under the strict product of
  `reward_breakdown`. This is what the benchmark actually reports.

The gap between them is the paper's point: Syringe earns near the highest graded
credit while its failure rate stays in the same band as everyone else, because
partial completion converts to zero reward.

**Uses the v3 numbers** (`paper_final_results/tau2/`), not the older snapshot in
`results_snapshots/cosql_tau2_agg.json`, which still carries Syringe v1 at 0.193.
"""))
A(code('''
def strict_reward(ri):
    """Product of reward_breakdown -- tau2's own `reward` credits escalation."""
    rb = (ri.get("reward_breakdown") if isinstance(ri, dict) else None) or {}
    if not rb:
        return 0.0
    v = 1.0
    for x in rb.values():
        if isinstance(x, (int, float)):
            v *= x
    return v

t2 = []
for f in sorted((PFR / "tau2").glob("*.json")):
    cond = "syringe" if "syringe" in f.stem else f.stem.replace("baseline_", "")
    sims = json.load(open(f))["simulations"]
    # A sim with no reward_breakdown could not be scored -> counts as a FAILURE,
    # not as absent; dropping it would shrink that condition's denominator.
    p = [strict_reward(s.get("reward_info") or {}) for s in sims]
    env = [float(np.mean([a.get("reward") or 0 for a in ea]))
           for s in sims
           if (ea := (s.get("reward_info") or {}).get("env_assertions"))]
    t2.append({"condition": cond, "label": PRETTY.get(cond, cond), "n": len(p),
               "pass1": sum(1 for x in p if x >= 1.0) / len(p),
               "env_graded": float(np.mean(env)) if env else 0.0,
               "is_ours": cond == "syringe"})

T2 = pd.DataFrame(t2)
T2["failure_rate"] = 1.0 - T2.pass1
print(T2[["label", "n", "env_graded", "pass1", "failure_rate"]]
      .sort_values("failure_rate")
      .to_string(index=False, float_format=lambda x: f"{x:.4f}"))
'''))

A(code('''
fig, ax = plt.subplots(figsize=(7.4, 5.4))

xpad = (T2.env_graded.max() - T2.env_graded.min()) * 0.18
ypad = (T2.failure_rate.max() - T2.failure_rate.min()) * 0.22
ax.set_xlim(T2.env_graded.min() - xpad, T2.env_graded.max() + xpad)
ax.set_ylim(T2.failure_rate.min() - ypad, T2.failure_rate.max() + ypad)

lp = LabelPlacer(ax)
lp.reserve_markers(T2.env_graded.values, T2.failure_rate.values)

# Label the most CROWDED points first. Placing "ours" first looks appealing but
# starves its neighbours: they then get shoved onto the label just reserved.
# Crowding = number of other points within a small display-space radius.
_px = np.array([lp._display(a, b) for a, b in zip(T2.env_graded, T2.failure_rate)])
_d = np.hypot(_px[:, None, 0] - _px[None, :, 0], _px[:, None, 1] - _px[None, :, 1])
T2 = T2.assign(crowding=(_d < 90).sum(axis=1))
order = T2.sort_values(["crowding", "is_ours"], ascending=[False, False])
for _, r in order.iterrows():
    ax.scatter(r.env_graded, r.failure_rate,
               s=340 if r.is_ours else 120,
               marker="*" if r.is_ours else "o",
               c=C_OURS if r.is_ours else C_BASE,
               edgecolor="#222222", linewidth=1.6 if r.is_ours else 0.7,
               zorder=6 if r.is_ours else 4)
    lp.add(r.env_graded, r.failure_rate, r.label,
           fontsize=10.5 if r.is_ours else 8.8,
           color=C_OURS if r.is_ours else "#3d3d3d",
           weight="bold" if r.is_ours else "normal")

ax.set_xlabel("Environment assertions satisfied   (graded, mean over 114 tasks)")
ax.set_ylabel(r"Failure rate   $1-\\mathrm{pass@1}$   (strict)")
ax.set_title(r"$\\tau^2$-bench",
             fontweight="bold", pad=12)

fig.tight_layout()
save(fig, str(FIGDIR / "fig_tau2_failure"))
plt.show()
'''))

A(md("## 6 · Export the underlying numbers"))
A(code('''
out = {
    "tokenizer": TOKENIZER,
    "sources": {"v1_baselines": str(DB_OLD), "v3_syringe": str(DB_NEW),
                "accuracies": str(PFR)},
    "note": ("Memory tokens are the injected memory block only. tau2 and CORAL "
             "are excluded from the token figures: tau2 renders memory into "
             "message history and CORAL's agent_exchange payloads are retrieval "
             "stubs, so neither exposes a separable memory slot."),
    "efficiency": json.loads(EFF.to_json(orient="records")),
    "evidence": json.loads(EV.to_json(orient="records")),
    "tau2": json.loads(T2.to_json(orient="records")),
}
p = FIGDIR / "memory_figures_data.json"
p.write_text(json.dumps(out, indent=1))
print("wrote", p)

print("\\nFigures (one graph per image):")
for f in ["fig_memory_efficiency_locomo", "fig_memory_efficiency_cosql",
          "fig_evidence_precision", "fig_evidence_recall_cost",
          "fig_tau2_failure"]:
    for ext in ("pdf", "png"):
        q = FIGDIR / f"{f}.{ext}"
        if q.exists():
            print(f"  {q.name:<38} {q.stat().st_size/1024:>7.0f} KB")
'''))

nb = {"cells": C,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                  "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
os.makedirs(OUT_DIR, exist_ok=True)
path = os.path.join(OUT_DIR, "F1_memory_efficiency.ipynb")
with open(path, "w") as f:
    json.dump(nb, f, indent=1)
print("wrote", path)
