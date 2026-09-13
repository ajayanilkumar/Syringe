"""Generate notebooks/figures/F4_value_binding.ipynb.

Three figures, one graph per image:

  fig_value_binding_cosql   value-binding error on CoSQL SQL literals
  fig_accuracy_vs_context   execution accuracy against context tokens per turn
  fig_context_efficiency_mean  mean score against context tokens, both benchmarks

    python scripts/build_binding_figures_notebook.py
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
# Value binding & context efficiency

Three figures, one graph per image.

| figure | y axis | what it answers |
|---|---|---|
| `fig_value_binding_cosql` | Unsupported literals (%) | when the agent writes a value into a query, was that value ever actually in its context? |
| `fig_accuracy_vs_context` | CoSQL execution accuracy | how much accuracy does each system reach per context token drawn? |
| `fig_context_efficiency_mean` | Mean score across benchmarks | the same trade-off averaged over both measurable benchmarks |

One Syringe throughout — the run reported in the main table (CoSQL exec acc
0.5522). Its context tokens come from the observability capture of that same run.

## Figure 1 — what "unsupported literal" means

Every quoted literal in a generated SQL statement is a value the model committed
to: `WHERE country = 'Haiti'`. That value has to have come from somewhere. We
take each literal from the agent's **output** and look for it in the agent's own
**input context** for that turn:

* **supported** — the literal appears verbatim in the context that was provided
* **unsupported** — it does not, so the model produced it from nothing

$$\text{unsupported} = 100 \times \frac{\text{literals not found in context}}{\text{total literals}}$$

This is a direct measure of whether memory preserved the values a query needs.
When a memory system paraphrases `'Haiti'` away, the agent has to invent it, and
an invented literal is a silently wrong query rather than a crash.

**Lower is better.**

## Figure 2 — accuracy against context drawn

Execution accuracy against the average number of memory tokens injected per
turn. Context tokens are the recurring input cost of a memory system, so the
upper-left corner is the desirable one: more accuracy from less context.

## Scope

CoSQL only. tau2 renders memory into message history and its captured prompts
are truncated at 20,001 chars, so an "is this literal in the context?" test is
not answerable there — the context we can see is incomplete, and a missing
literal would be indistinguishable from a truncated one. CORAL and LoCoMo carry
no tool calls or SQL, so there are no literals to bind.

> Both DBs are opened read-only; opening them through the normal store triggers
> a migration that writes to the file.
"""))

A(md("## Setup"))
A(code('''
import sys, os, json, re, sqlite3
from pathlib import Path
from collections import Counter, defaultdict
from statistics import mean

REPO = Path("/Users/anilrao/Documents/GitHub/Syringe")
sys.path.insert(0, str(REPO / "paper" / "figures"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from _memory_extract import (DB_OLD, DB_NEW, load_exchanges, count_tokens,
                             TOKENIZER, CONDITIONS)
from _figstyle import use_paper_style, save, LabelPlacer, PRETTY, C_OURS, C_BASE

use_paper_style()
sns.set_style("whitegrid", {"axes.edgecolor": "#333333",
                            "grid.color": "#cfcfcf", "axes.grid": True})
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

A(md("""## 1 · Classify every SQL literal

Read each CoSQL `agent_exchange` span, pull the quoted literals out of the
generated SQL, and check each against that same turn's input context.

Numeric-only literals are skipped: `'1'` or `'2020'` appears incidentally in
almost any context, so counting them would score coincidence rather than
retention.
"""))
A(code('''
_COND_RE = [(c, re.compile(r"\\b" + re.escape(c) + r"\\b"))
            for c in sorted(CONDITIONS, key=len, reverse=True)]

def condition_of(label):
    """Baselines are tagged in the session label; Syringe's runs are not."""
    low = (label or "").lower()
    for cond, rx in _COND_RE:
        if rx.search(low):
            return cond
    if low.startswith(("cosql ", "tau2 ", "coral ", "convmem ")):
        return "syringe"
    return None

RX_LITERAL = re.compile(r"'([^']{1,60})'")

rows = []
for db in (DB_OLD, DB_NEW):
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    labels = {s: (l or "") for s, l in con.execute("select session_id, label from sessions")}
    is_new = db == DB_NEW
    q = ("select session_id, fields from spans "
         "where name='agent_exchange' and fields is not null")
    for sid, raw in con.execute(q):
        try:
            d = json.loads(raw)
        except Exception:
            continue
        if (d.get("benchmark") or "") != "cosql":
            continue
        cond = condition_of(labels.get(sid, ""))
        if cond is None:
            continue
        # Syringe from the reported run's capture, baselines from the other.
        if (cond == "syringe") != is_new:
            continue

        ctx = d.get("payload_input") or ""
        out = d.get("payload_output") or ""
        for m in RX_LITERAL.finditer(out):
            v = m.group(1)
            if not v.strip() or v.strip().isdigit():
                continue          # bare numbers match by coincidence
            rows.append({"condition": cond, "supported": v in ctx})
    con.close()

LIT = pd.DataFrame(rows)
B = (LIT.groupby("condition")
        .agg(literals=("supported", "size"), supported=("supported", "sum"))
        .reset_index())
B["unsupported"] = B.literals - B.supported
B["unsupported_pct"] = 100.0 * B.unsupported / B.literals
B["label"] = B.condition.map(lambda c: PRETTY.get(c, c))
B["is_ours"] = B.condition == "syringe"

print(B[["label", "literals", "unsupported", "unsupported_pct"]]
      .sort_values("unsupported_pct")
      .to_string(index=False, float_format=lambda x: f"{x:.1f}"))
'''))

A(md("## 2 · Figure — value binding"))
A(code('''
g = B.sort_values("unsupported_pct")
pal = [C_OURS if o else C_BASE for o in g.is_ours]

fig, ax = plt.subplots(figsize=(8.4, 4.6))
sns.barplot(data=g, x="label", y="unsupported_pct", hue="label",
            palette=pal, legend=False, ax=ax,
            edgecolor="#111111", linewidth=1.0)

for bar, o in zip(ax.patches, g.is_ours):
    bar.set_linewidth(1.9 if o else 0.7)

ax.set_xlabel("")
ax.set_ylabel("Unsupported literals (%)")
ax.set_title("Value Binding (CoSQL)", fontweight="bold", pad=11)
ax.set_xticks(range(len(g)))
ax.set_xticklabels(g.label, rotation=20, ha="right")
for tick, o in zip(ax.get_xticklabels(), g.is_ours):
    if o:
        tick.set_fontweight("bold")
        tick.set_color(C_OURS)
ax.grid(axis="x", visible=False)
ax.set_ylim(0, g.unsupported_pct.max() * 1.15)

fig.tight_layout()
save(fig, str(FIGDIR / "fig_value_binding_cosql"))
plt.show()
'''))

A(md("""## 3 · Figure — accuracy against context drawn

Context tokens are the injected memory block only, isolated from the rendered
prompt: the system preamble and the question are excluded, since a fixed
preamble is identical across conditions and would compress the differences.
"""))
A(code('''
tok = Counter()
n = Counter()
for db in (DB_OLD, DB_NEW):
    is_new = db == DB_NEW
    for r in load_exchanges(db):
        if r["benchmark"] != "cosql":
            continue
        if (r["condition"] == "syringe") != is_new:
            continue
        tok[r["condition"]] += count_tokens(r["memory_text"])
        n[r["condition"]] += 1

acc = {}
for f in sorted((PFR / "cosql_long").glob("*.jsonl")):
    cond = "syringe" if "syringe" in f.stem else f.stem.replace("baseline_", "")
    v = [x["metrics"].get("accuracy") or 0.0 for x in load_multi(f) if not x.get("error")]
    if v:
        acc[cond] = mean(v)

E = pd.DataFrame([{"condition": c, "label": PRETTY.get(c, c),
                   "context_tokens": tok[c] / n[c], "accuracy": acc[c],
                   "is_ours": c == "syringe"}
                  for c in acc if n[c]])
print(E.sort_values("accuracy", ascending=False)
       .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
'''))

A(code('''
fig, ax = plt.subplots(figsize=(7.4, 5.0))

ax.set_xlim(E.context_tokens.min() * 0.78, E.context_tokens.max() * 1.22)
pad = (E.accuracy.max() - E.accuracy.min()) * 0.22
ax.set_ylim(E.accuracy.min() - pad, E.accuracy.max() + pad)

lp = LabelPlacer(ax)
lp.reserve_markers(E.context_tokens.values, E.accuracy.values)

# Crowded points first, so a dense cluster resolves before the roomy points
# consume the free space around it.
px = np.array([lp._display(x, y) for x, y in zip(E.context_tokens, E.accuracy)])
dd = np.hypot(px[:, None, 0] - px[None, :, 0], px[:, None, 1] - px[None, :, 1])
E2 = E.assign(crowding=(dd < 90).sum(axis=1))

for _, r in E2.sort_values(["crowding", "is_ours"], ascending=[False, False]).iterrows():
    ax.scatter(r.context_tokens, r.accuracy,
               s=340 if r.is_ours else 120,
               marker="*" if r.is_ours else "o",
               c=C_OURS if r.is_ours else C_BASE,
               edgecolor="#111111", linewidth=1.5 if r.is_ours else 0.7,
               zorder=6 if r.is_ours else 4)
    lp.add(r.context_tokens, r.accuracy, r.label,
           fontsize=10.4 if r.is_ours else 8.8,
           color=C_OURS if r.is_ours else "#3d3d3d",
           weight="bold" if r.is_ours else "normal")

ax.set_xlabel("Average context tokens drawn per turn")
ax.set_ylabel("CoSQL execution accuracy")
ax.set_title("Execution Accuracy vs. Context Drawn", fontweight="bold", pad=11)

fig.tight_layout()
save(fig, str(FIGDIR / "fig_accuracy_vs_context"))
plt.show()
'''))

A(md(r"""## 4 · Figure — averaged across benchmarks

The same trade-off summarised over both measurable benchmarks: mean context
tokens against the mean score.

**"Mean score", not "accuracy".** The two benchmarks are graded differently —
CoSQL by execution accuracy, LoCoMo by token-F1 — so their average is a summary
index with no unit, not an accuracy. The per-benchmark figure above stays the
primary evidence; this one exists to show the frontier in a single panel.

**Two of four benchmarks.** tau2 and CORAL contribute nothing here: tau2 renders
memory into the message history and its captured prompts are truncated at
20,001 chars, and CORAL's `agent_exchange` payloads are 75-char retrieval stubs.
Neither exposes a separable context block, so neither can be measured rather
than being estimated.
"""))
A(code('''
tokL, nL = Counter(), Counter()
for db in (DB_OLD, DB_NEW):
    is_new = db == DB_NEW
    for r in load_exchanges(db):
        if (r["condition"] == "syringe") != is_new:
            continue
        tokL[(r["benchmark"], r["condition"])] += count_tokens(r["memory_text"])
        nL[(r["benchmark"], r["condition"])] += 1

accL = {("cosql", c): v for c, v in acc.items()}
for f in sorted((PFR / "locomo_n1").glob("*.json")):
    cond = "syringe" if "syringe" in f.stem else f.stem.replace("baseline_", "")
    pq = load_multi(f)[0]["metrics"]["per_qa"]
    accL[("convmem", cond)] = mean(q.get("f1") or 0.0 for q in pq)

BENCH2 = ["cosql", "convmem"]
recs = []
for c in sorted({k[1] for k in accL}):
    if not all((b, c) in accL and nL[(b, c)] for b in BENCH2):
        continue
    # Unweighted mean of the per-benchmark values: each benchmark counts once,
    # regardless of how many turns it happens to contain.
    recs.append({"condition": c, "label": PRETTY.get(c, c),
                 "context_tokens": mean(tokL[(b, c)] / nL[(b, c)] for b in BENCH2),
                 "score": mean(accL[(b, c)] for b in BENCH2),
                 "is_ours": c == "syringe"})

M = pd.DataFrame(recs)
print(M.sort_values("score", ascending=False)
       .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
'''))

A(code('''
fig, ax = plt.subplots(figsize=(7.4, 5.0))

ax.set_xscale("log")
ax.set_xlim(M.context_tokens.min() * 0.55, M.context_tokens.max() * 2.0)
pad = (M.score.max() - M.score.min()) * 0.20
ax.set_ylim(M.score.min() - pad, M.score.max() + pad)

lp = LabelPlacer(ax)
lp.reserve_markers(M.context_tokens.values, M.score.values)

px = np.array([lp._display(x, y) for x, y in zip(M.context_tokens, M.score)])
dd = np.hypot(px[:, None, 0] - px[None, :, 0], px[:, None, 1] - px[None, :, 1])
M2 = M.assign(crowding=(dd < 90).sum(axis=1))

for _, r in M2.sort_values(["crowding", "is_ours"], ascending=[False, False]).iterrows():
    ax.scatter(r.context_tokens, r.score,
               s=340 if r.is_ours else 120,
               marker="*" if r.is_ours else "o",
               c=C_OURS if r.is_ours else C_BASE,
               edgecolor="#111111", linewidth=1.5 if r.is_ours else 0.7,
               zorder=6 if r.is_ours else 4)
    lp.add(r.context_tokens, r.score, r.label,
           fontsize=10.4 if r.is_ours else 8.8,
           color=C_OURS if r.is_ours else "#3d3d3d",
           weight="bold" if r.is_ours else "normal")

ax.set_xlabel("Average context tokens drawn per turn   (log scale)")
ax.set_ylabel("Mean score across benchmarks")
ax.set_title("Context Efficiency", fontweight="bold", pad=11)

fig.tight_layout()
save(fig, str(FIGDIR / "fig_context_efficiency_mean"))
plt.show()
'''))

A(md("## 5 · Export"))
A(code('''
out = {
    "tokenizer": TOKENIZER,
    "value_binding": {
        "definition": ("A quoted SQL literal in the agent's output is 'supported' if it "
                       "appears verbatim in that turn's input context, 'unsupported' "
                       "otherwise. Bare numeric literals are excluded: they match by "
                       "coincidence in almost any context."),
        "scope": ("CoSQL only. tau2 prompts are truncated at 20001 chars so a missing "
                  "literal is indistinguishable from a truncated one; CORAL and LoCoMo "
                  "carry no SQL or tool calls."),
        "rows": json.loads(B.to_json(orient="records")),
    },
    "context_efficiency_mean": {
        "definition": ("Unweighted mean over the two measurable benchmarks. CoSQL is "
                       "graded by execution accuracy and LoCoMo by token-F1, so the "
                       "average is a summary index with no unit -- reported as 'mean "
                       "score', not accuracy. tau2 and CORAL expose no separable "
                       "context block and are excluded."),
        "rows": json.loads(M.to_json(orient="records")),
    },
    "accuracy_vs_context": {
        "definition": ("Context tokens = the injected memory block only, isolated from "
                       "the rendered prompt (preamble and question excluded)."),
        "rows": json.loads(E.to_json(orient="records")),
    },
}
p = FIGDIR / "value_binding_data.json"
p.write_text(json.dumps(out, indent=1))
print("wrote", p)

for f in ["fig_value_binding_cosql", "fig_accuracy_vs_context",
          "fig_context_efficiency_mean"]:
    for ext in ("pdf", "png"):
        q = FIGDIR / f"{f}.{ext}"
        if q.exists():
            print(f"  {q.name:<34} {q.stat().st_size/1024:>7.0f} KB")
'''))

nb = {"cells": C,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                  "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
os.makedirs(OUT_DIR, exist_ok=True)
path = os.path.join(OUT_DIR, "F4_value_binding.ipynb")
with open(path, "w") as f:
    json.dump(nb, f, indent=1)
print("wrote", path)
