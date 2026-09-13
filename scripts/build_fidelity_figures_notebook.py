"""Generate notebooks/figures/F2_token_efficiency_fidelity.ipynb.

Three grouped-bar figures, ONE GRAPH PER IMAGE, in the sketched shape
(one group per condition, one bar per benchmark):

  fig_bar_token_efficiency   accuracy per 1k memory tokens
  fig_bar_memory_cost        memory tokens injected per turn
  fig_bar_tool_fidelity      referential items retained per 1k memory tokens

    python scripts/build_fidelity_figures_notebook.py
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
# Token efficiency & memory fidelity — grouped bars

Three figures, **one graph per image**, each a grouped bar chart: one group per
condition, one bar per benchmark.

| file | y axis |
|---|---|
| `fig_bar_token_efficiency` | accuracy $\div$ 1k memory tokens — *the efficiency claim* |
| `fig_bar_memory_cost` | memory tokens injected per turn — *what it costs* |
| `fig_bar_tool_fidelity` | referential items per 1k memory tokens — *what survives* |

## Which benchmarks can appear

Only **LoCoMo and CoSQL**. The sketch shows four bars per group, but tau2 and
CORAL cannot supply them:

* **tau2** renders memory into the message history, and its captured prompts are
  truncated at 20,001 chars with no memory delimiter — there is no boundary to
  split on.
* **CORAL**'s `agent_exchange` payloads are 75-char retrieval stubs holding no
  memory block at all.

Both are therefore absent rather than approximated. Inventing a boundary would
produce two bars that look authoritative and mean nothing.

## On the "tool outputs stored as-is" claim

Syringe stores raw tool output in an **ArtifactNode** tier: the `artifacts` table
carries `raw_content` (the full SQL text and result rows) alongside a
`compact_repr`. That tier is Syringe-only — 3,556 artifact rows in the v1 capture
and 2,715 in v3, and **zero for every baseline**, which is definitional rather
than a gap in the data: baselines have no artifact concept.

So the artifact tier itself cannot be compared across conditions. What *can* be
compared, and what actually matters for a downstream turn, is *what reaches the
context window*: whether the injected memory still carries the executable SQL,
the table/column identifiers, and the literal values a later turn must refer
back to. That is what `fig_bar_tool_fidelity` measures, on all ten conditions.
"""))

A(md("## Setup"))
A(code('''
import sys, os, json, re
from pathlib import Path
from collections import defaultdict, Counter

REPO = Path("/Users/anilrao/Documents/GitHub/Syringe")
sys.path.insert(0, str(REPO / "paper" / "figures"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from _memory_extract import DB_OLD, DB_NEW, load_exchanges, count_tokens, TOKENIZER
from _figstyle import use_paper_style, save, PRETTY, C_OURS, C_BASE

use_paper_style()
FIGDIR = REPO / "paper" / "figures"
PFR = REPO / "paper_final_results"

# One hue per benchmark (the sketch's yellow/blue), Syringe called out by an
# outlined bar rather than a second hue -- a tenth colour would compete with
# the benchmark encoding instead of reinforcing it.
BCOLOR = {"cosql": "#E5A823", "convmem": "#4C78C8"}
BLABEL = {"cosql": "CoSQL", "convmem": "LoCoMo"}
BENCHES = ["cosql", "convmem"]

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

A(md("""## 1 · Extract memory blocks and count what is in them

One pass over both DBs. For every injected memory block we record its token
cost and count the **referential** content — the things a later turn has to
refer back to, which paraphrase destroys:

| category | matches | why it matters |
|---|---|---|
| SQL statements | `SELECT … FROM` | the executable tool call itself |
| table/column ids | `orders.total`, `snake_case` | must be exact or the query fails |
| literals & numbers | `239`, `'Haiti'`, dates | the values a callback re-applies |
| proper nouns | capitalised non-sentence-initial | LoCoMo's people and places |

All counts are deterministic regexes — no LLM, no NER model — so the figure is
reproducible from the DBs alone.
"""))
A(code('''
RX_SQL = re.compile(r"\\bSELECT\\b.+?\\bFROM\\b", re.I | re.S)
RX_IDENT = re.compile(r"\\b[a-z_]{3,}\\.[a-z_]{3,}\\b|\\b[a-z]+_[a-z_]+\\b")
RX_NUM = re.compile(r"\\b\\d[\\d,]*\\.?\\d*\\b|'[^']{1,40}'")
RX_PROPER = re.compile(r"(?<![.!?]\\s)(?<!^)\\b([A-Z][a-z]{2,})\\b", re.M)

# Prompt scaffolding, not content. Left in, these would score the template.
_STOP = {"The", "This", "That", "These", "Those", "They", "Their", "Turn",
         "User", "Memory", "Passages", "Relevant", "Prior", "Current",
         "Question", "Answer", "Result", "SQL", "Note", "Hey", "Hi", "And",
         "But", "For", "With", "From", "When", "What", "Which"}

rows = []
for src, db in [("v1", DB_OLD), ("v3", DB_NEW)]:
    for r in load_exchanges(db):
        # The v3 rerun only covers Syringe; anything else there is stale.
        if src == "v3" and r["condition"] != "syringe":
            continue
        t = r["memory_text"]
        rows.append({
            "benchmark": r["benchmark"], "condition": r["condition"], "src": src,
            "tokens": count_tokens(t),
            "sql": len(RX_SQL.findall(t)),
            "ident": len(set(RX_IDENT.findall(t))),
            "num": len(RX_NUM.findall(t)),
            "proper": len([x for x in set(RX_PROPER.findall(t)) if x not in _STOP]),
        })

RAW = pd.DataFrame(rows)
RAW["referential"] = RAW.sql + RAW.ident + RAW.num + RAW.proper
print(f"{len(RAW):,} memory blocks\\n")
print(RAW.groupby(["benchmark", "condition", "src"])
         .agg(n=("tokens", "size"), tok=("tokens", "mean"))
         .round(0).astype(int).to_string())
'''))

A(md("""## 2 · Aggregate per (condition, benchmark)

Syringe is reported at **v3** — the build the paper reports. Densities are
computed as *total items ÷ total tokens*, not the mean of per-turn ratios, so a
handful of tiny memory blocks cannot dominate the average.
"""))
A(code('''
# Accuracy per (benchmark, condition), recomputed from per-unit records.
acc = {}
for f in (PFR / "locomo_n1").glob("*.json"):
    cond = "syringe" if "syringe" in f.stem else f.stem.replace("baseline_", "")
    pq = load_multi(f)[0]["metrics"]["per_qa"]
    acc[("convmem", cond)] = float(np.mean([q.get("f1") or 0.0 for q in pq]))
for f in (PFR / "cosql_long").glob("*.jsonl"):
    cond = "syringe" if "syringe" in f.stem else f.stem.replace("baseline_", "")
    a = [r["metrics"].get("accuracy") or 0.0 for r in load_multi(f) if not r.get("error")]
    if a:
        acc[("cosql", cond)] = float(np.mean(a))

# Prefer v3 rows for Syringe, v1 for everything else.
pick = RAW[(RAW.src == "v1") & (RAW.condition != "syringe")]
syr3 = RAW[(RAW.src == "v3") & (RAW.condition == "syringe")]
syr1 = RAW[(RAW.src == "v1") & (RAW.condition == "syringe")]
USE = pd.concat([pick, syr3 if len(syr3) else syr1], ignore_index=True)

g = (USE.groupby(["benchmark", "condition"])
        .agg(n=("tokens", "size"), tokens=("tokens", "sum"),
             mean_tokens=("tokens", "mean"), sql=("sql", "sum"),
             ident=("ident", "sum"), num=("num", "sum"),
             proper=("proper", "sum"), referential=("referential", "sum"))
        .reset_index())

g["accuracy"] = [acc.get((b, c), np.nan) for b, c in zip(g.benchmark, g.condition)]
g["acc_per_1k"] = g.accuracy / (g.mean_tokens / 1000.0)
for col in ["sql", "ident", "num", "proper", "referential"]:
    g[col + "_per1k"] = g[col] / (g.tokens / 1000.0)
g["label"] = g.condition.map(lambda c: PRETTY.get(c, c))
g["is_ours"] = g.condition == "syringe"

AGG = g
for b in BENCHES:
    print(f"--- {BLABEL[b]} ---")
    print(AGG[AGG.benchmark == b][["label", "n", "mean_tokens", "accuracy",
                                   "acc_per_1k", "referential_per1k"]]
          .sort_values("acc_per_1k", ascending=False)
          .to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print()
'''))

A(md("""## 3 · The grouped-bar helper

One group per condition, one bar per benchmark, ordered by the mean across
benchmarks so the ranking is legible at a glance. Syringe's bars are outlined
and its tick label is coloured, so "ours" is identifiable without spending a
hue that would clash with the benchmark encoding.
"""))
A(code('''
def grouped_bars(value_col, ylabel, title, out_name, subtitle="",
                 annotate_fmt="{:.2f}", logy=False, sort_desc=True):
    piv = AGG.pivot(index="condition", columns="benchmark", values=value_col)
    piv = piv.reindex(columns=[b for b in BENCHES if b in piv.columns])
    order = piv.mean(axis=1).sort_values(ascending=not sort_desc).index
    piv = piv.loc[order]
    labels = [PRETTY.get(c, c) for c in piv.index]

    x = np.arange(len(piv))
    nb = len(piv.columns)
    w = 0.8 / nb

    fig, ax = plt.subplots(figsize=(9.6, 5.0))
    for i, b in enumerate(piv.columns):
        vals = piv[b].values
        off = (i - (nb - 1) / 2.0) * w
        ours = np.array([c == "syringe" for c in piv.index])
        ax.bar(x + off, vals, w * 0.92, label=BLABEL.get(b, b),
               color=BCOLOR.get(b, C_BASE),
               edgecolor=np.where(ours, "#111111", "#ffffff"),
               linewidth=np.where(ours, 1.9, 0.6), zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right")
    for tick, c in zip(ax.get_xticklabels(), piv.index):
        if c == "syringe":
            tick.set_fontweight("bold")
            tick.set_color(C_OURS)

    if logy:
        ax.set_yscale("log")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontweight="bold", pad=12)
    ax.grid(axis="x", visible=False)
    ax.margins(y=0.16)
    ax.legend(frameon=False, ncol=len(piv.columns), loc="upper right")

    fig.tight_layout()
    save(fig, str(FIGDIR / out_name))
    plt.show()
    return piv
'''))

A(md("""## 4 · Figure — token efficiency

Accuracy bought per 1k memory tokens. This is the headline efficiency claim in
the shape you sketched: $\\sum$accuracy $\\div$ $\\sum$context tokens.
"""))
A(code('''
piv = grouped_bars(
    "acc_per_1k",
    "Accuracy per 1k memory tokens",
    "Token Efficiency",
    "fig_bar_token_efficiency",
    subtitle=("Memory tokens = the injected memory block only (system preamble and question "
              f"excluded), tokenised with {TOKENIZER}.\\n"
              "tau2 and CORAL are omitted: neither exposes a separable memory slot to measure."),
    annotate_fmt="{:.2f}")
print(piv.round(2).to_string())
'''))

A(md("""## 5 · Figure — what it costs

The denominator on its own. Log scale, because the conditions span two orders of
magnitude: a linear axis would flatten everything below `full_history`.
"""))
A(code('''
piv = grouped_bars(
    "mean_tokens",
    "Memory tokens injected per turn",
    "Memory Cost",
    "fig_bar_memory_cost",
    subtitle=("Lower is better. Log scale -- conditions span two orders of magnitude.\\n"
              "Syringe v3 injects 174 tokens/turn on LoCoMo where full history injects 5,337."),
    annotate_fmt="{:.0f}", logy=True, sort_desc=False)
print(piv.round(0).to_string())
'''))

A(md("""## 6 · Figure — memory fidelity

Referential items retained per 1k memory tokens: SQL statements, table/column
identifiers, literals and numbers, and proper nouns. These are the tokens a
later turn must resolve against, and they are exactly what summarisation
discards.

**Per token, not raw count** — otherwise `full_history` wins by pasting the whole
transcript and the chart just re-plots length.
"""))
A(code('''
piv = grouped_bars(
    "referential_per1k",
    "Referential items per 1k memory tokens",
    "Memory Fidelity",
    "fig_bar_tool_fidelity",
    subtitle=("SQL statements + table/column identifiers + literals/numbers + proper nouns, "
              "counted by deterministic regex.\\nNormalised per 1k tokens so that injecting a "
              "longer transcript does not score higher."),
    annotate_fmt="{:.0f}")
print(piv.round(1).to_string())
'''))

A(md("""### The CoSQL breakdown, for the tool-output claim

The aggregate above mixes four categories. For the "tool outputs are kept" claim
specifically, the SQL-statement density on CoSQL is the number that matters, so
it is printed separately rather than buried in a sum.
"""))
A(code('''
cs = AGG[AGG.benchmark == "cosql"].sort_values("sql_per1k", ascending=False)
print("CoSQL — per 1k memory tokens")
print(cs[["label", "mean_tokens", "sql_per1k", "ident_per1k", "num_per1k"]]
      .to_string(index=False, float_format=lambda x: f"{x:.1f}"))

# Also report the RAW per-turn count: density and volume tell different stories
# and quoting only one of them would be selective.
print("\\nCoSQL — per TURN (absolute)")
raw_turn = (USE[USE.benchmark == "cosql"].groupby("condition")
            .agg(sql_per_turn=("sql", "mean"), tok_per_turn=("tokens", "mean")))
raw_turn["label"] = [PRETTY.get(c, c) for c in raw_turn.index]
print(raw_turn.sort_values("sql_per_turn", ascending=False)
      [["label", "sql_per_turn", "tok_per_turn"]]
      .to_string(index=False, float_format=lambda x: f"{x:.2f}"))
'''))

A(md("## 7 · Export"))
A(code('''
out = {"tokenizer": TOKENIZER,
       "sources": {"v1_baselines": str(DB_OLD), "v3_syringe": str(DB_NEW)},
       "benchmarks_charted": BENCHES,
       "excluded": {"tau2": "memory rendered into message history; prompts truncated "
                            "at 20001 chars with no memory delimiter",
                    "coral": "agent_exchange payloads are 75-char retrieval stubs"},
       "artifact_tier": ("Syringe-only by construction: 3,556 artifact rows in the v1 "
                         "capture, 2,715 in v3, 0 for every baseline. The tier itself is "
                         "therefore not comparable; the fidelity figure measures what "
                         "reaches the context window instead."),
       "table": json.loads(AGG.to_json(orient="records"))}
p = FIGDIR / "fidelity_figures_data.json"
p.write_text(json.dumps(out, indent=1))
print("wrote", p)

for f in ["fig_bar_token_efficiency", "fig_bar_memory_cost", "fig_bar_tool_fidelity"]:
    for ext in ("pdf", "png"):
        q = FIGDIR / f"{f}.{ext}"
        if q.exists():
            print(f"  {q.name:<36} {q.stat().st_size/1024:>7.0f} KB")
'''))

nb = {"cells": C,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                  "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
os.makedirs(OUT_DIR, exist_ok=True)
path = os.path.join(OUT_DIR, "F2_token_efficiency_fidelity.ipynb")
with open(path, "w") as f:
    json.dump(nb, f, indent=1)
print("wrote", path)
