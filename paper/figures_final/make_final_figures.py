"""Three paper figures. Regenerate:  python paper/figures_final/make_final_figures.py

  fig1_context_efficiency.pdf   mean score (4 benchmarks) vs context tokens drawn
  fig2_evidence_density.pdf     gold evidence delivered per 1k context tokens
  fig3_value_binding.pdf        SQL literals the model wrote but never saw
  fig4_locomo_by_category.pdf   LoCoMo F1 per question type

Every number is recomputed from per-unit records (per_qa / details / simulations
/ observability spans) rather than read from a stored aggregate, so a runner-side
aggregation bug cannot reach the paper.

DB safety: both observability DBs are opened `mode=ro`. Opening them through the
normal store triggers an additive migration that WRITES to the file.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import sys
from collections import Counter
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "paper", "figures"))

from _memory_extract import DB_OLD, DB_NEW, load_exchanges, count_tokens  # noqa: E402
from _figstyle import LabelPlacer  # noqa: E402

PFR = os.path.join(ROOT, "paper_final_results")

# --------------------------------------------------------------------------
# Style. Muted categorical palette, boxed axes, light grid -- the convention in
# EMNLP/ACL camera-ready figures. Ours is the single saturated colour so it
# reads without a legend; baselines share one recessive tone because with ten
# conditions on an axis, ten hues make identity harder, not easier.
# --------------------------------------------------------------------------
OURS = "#B5342A"
BASE = "#6E8CAE"
BASE_DARK = "#4A6785"
INK = "#1a1a1a"
MUTED = "#8a8a8a"

sns.set_theme(style="whitegrid", context="paper")
plt.rcParams.update({
    "figure.dpi": 200, "savefig.dpi": 600,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    # Type 42 keeps PDF text selectable and searchable in the camera-ready.
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 10, "axes.titlesize": 12, "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9,
    "axes.spines.top": True, "axes.spines.right": True,
    "axes.edgecolor": "#2b2b2b", "axes.linewidth": 0.9,
    "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": "#3a3a3a", "ytick.color": "#3a3a3a",
    "grid.color": "#d8d8d8", "grid.linewidth": 0.6,
    "axes.facecolor": "white", "figure.facecolor": "white",
})

PRETTY = {"syringe": "Syringe", "mem0": "Mem0", "zep": "Zep", "amem": "A-Mem",
          "langmem": "LangMem", "llamaindex": "LlamaIndex", "resum": "ReSum",
          "sliding_window_k3": "Sliding window", "recent_history": "Recent history",
          "full_history": "Full history"}

CONDITIONS = list(PRETTY)
_COND_RE = [(c, re.compile(r"\b" + re.escape(c) + r"\b"))
            for c in sorted(CONDITIONS, key=len, reverse=True)]


def load_multi(path):
    """Read a file holding one or more concatenated JSON documents."""
    dec, s, i, out = json.JSONDecoder(), open(path).read(), 0, []
    while i < len(s):
        while i < len(s) and s[i] in " \n\t\r":
            i += 1
        if i >= len(s):
            break
        o, i = dec.raw_decode(s, i)
        out.append(o)
    return out


def cond_from_filename(path):
    stem = os.path.basename(path).rsplit(".", 1)[0]
    return "syringe" if "syringe" in stem else stem.replace("baseline_", "")


def condition_of(label):
    """Session label -> condition.

    Baselines are tagged explicitly (`cosql mem0 - world_1`). Syringe's own runs
    were labelled by benchmark alone, so an untagged label resolves to syringe;
    treating it as unknown would silently drop us from every figure.
    """
    low = (label or "").lower()
    for cond, rx in _COND_RE:
        if rx.search(low):
            return cond
    if low.startswith(("cosql ", "tau2 ", "coral ", "convmem ")):
        return "syringe"
    return None


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"{name}.{ext}"))
    print(f"wrote {name}.pdf / .png")


# ==========================================================================
# Scores, recomputed per benchmark from per-unit records.
# ==========================================================================
def benchmark_scores():
    S = {}

    def put(cond, bench, val):
        S.setdefault(cond, {})[bench] = val

    # CoSQL-Long: execution accuracy over dialogues.
    for f in sorted(os.listdir(os.path.join(PFR, "cosql_long"))):
        if not f.endswith(".jsonl"):
            continue
        p = os.path.join(PFR, "cosql_long", f)
        v = [r["metrics"].get("accuracy") or 0.0
             for r in load_multi(p) if not r.get("error")]
        if v:
            put(cond_from_filename(f), "CoSQL", mean(v))

    # LoCoMo N=1: token-F1 over the 199 probe questions.
    for f in sorted(os.listdir(os.path.join(PFR, "locomo_n1"))):
        if not f.endswith(".json"):
            continue
        p = os.path.join(PFR, "locomo_n1", f)
        pq = load_multi(p)[0]["metrics"]["per_qa"]
        put(cond_from_filename(f), "LoCoMo", mean(q.get("f1") or 0.0 for q in pq))

    # tau2 telecom: strict pass@1 = product of reward_breakdown. tau2's own
    # top-level `reward` credits escalation to a human agent as success.
    def strict(ri):
        rb = (ri.get("reward_breakdown") if isinstance(ri, dict) else None) or {}
        if not rb:
            return 0.0
        v = 1.0
        for x in rb.values():
            if isinstance(x, (int, float)):
                v *= x
        return v

    for f in sorted(os.listdir(os.path.join(PFR, "tau2"))):
        if not f.endswith(".json"):
            continue
        sims = json.load(open(os.path.join(PFR, "tau2", f)))["simulations"]
        # A sim with no reward_breakdown could not be scored -> counts as a
        # FAILURE, not as absent; dropping it would shrink that denominator.
        r = [strict(s.get("reward_info") or {}) for s in sims]
        put(cond_from_filename(f), "tau2", sum(1 for x in r if x >= 1.0) / len(r))

    # CORAL G1: MRR over scored draws.
    for c in json.load(open(os.path.join(PFR, "coral_g1",
                                         "coral_g1_v1_all_conditions.json"))):
        det = [d for d in c["details"] if d.get("gold")]
        if det:
            put(c["condition"], "CORAL",
                mean((1.0 / d["rank"]) if d.get("rank") else 0.0 for d in det))
    return S


# ==========================================================================
# Context tokens: the injected memory block only, isolated from the rendered
# prompt. Counting whole prompts would be meaningless -- a tau2 policy preamble
# is ~15k chars and identical across conditions, so it would swamp the signal.
# ==========================================================================
def context_tokens():
    tok, n = Counter(), Counter()
    for db in (DB_OLD, DB_NEW):
        is_new = db == DB_NEW
        for r in load_exchanges(db):
            # Syringe from the reported run's capture, baselines from the other.
            if (r["condition"] == "syringe") != is_new:
                continue
            tok[(r["benchmark"], r["condition"])] += count_tokens(r["memory_text"])
            n[(r["benchmark"], r["condition"])] += 1
    return {k: tok[k] / n[k] for k in n if n[k]}


# ==========================================================================
# Figure 1 -- context efficiency
# ==========================================================================
def fig1(S, TOK):
    BENCH = ["CoSQL", "tau2", "CORAL", "LoCoMo"]
    rows = []
    for c, sc in S.items():
        if not all(b in sc for b in BENCH):
            continue                      # needs all four to be comparable
        ct = [TOK[(b, c)] for b in ("cosql", "convmem") if (b, c) in TOK]
        if len(ct) < 2:
            continue
        rows.append({"condition": c, "label": PRETTY.get(c, c),
                     "score": mean(sc[b] for b in BENCH),
                     "tokens": mean(ct), "ours": c == "syringe"})
    D = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    ax.set_xscale("log")
    ax.set_xlim(D.tokens.min() * 0.55, D.tokens.max() * 2.1)
    pad = (D.score.max() - D.score.min()) * 0.22
    ax.set_ylim(D.score.min() - pad, D.score.max() + pad)

    lp = LabelPlacer(ax)
    lp.reserve_markers(D.tokens.values, D.score.values)
    # Label crowded points first: placing "ours" first starves its neighbours,
    # which then get shoved onto the label just reserved.
    px = np.array([lp._display(x, y) for x, y in zip(D.tokens, D.score)])
    dd = np.hypot(px[:, None, 0] - px[None, :, 0], px[:, None, 1] - px[None, :, 1])
    D = D.assign(crowd=(dd < 82).sum(axis=1))

    for _, r in D.sort_values(["crowd", "ours"], ascending=[False, False]).iterrows():
        ax.scatter(r.tokens, r.score,
                   s=270 if r.ours else 95,
                   marker="*" if r.ours else "o",
                   c=OURS if r.ours else BASE,
                   edgecolor=INK, linewidth=1.3 if r.ours else 0.7,
                   zorder=6 if r.ours else 4)
        lp.add(r.tokens, r.score, r.label,
               fontsize=9.8 if r.ours else 8.4,
               color=OURS if r.ours else "#333333",
               weight="bold" if r.ours else "normal")

    ax.set_xlabel("Context tokens drawn per turn")
    ax.set_ylabel("Mean score across four benchmarks")
    fig.tight_layout()
    save(fig, "fig1_context_efficiency")
    return D


# ==========================================================================
# Figure 2 -- evidence density
# ==========================================================================
def fig2(TOK):
    rows = []
    for f in sorted(os.listdir(os.path.join(PFR, "locomo_n1"))):
        if not f.endswith(".json"):
            continue
        cond = cond_from_filename(f)
        pq = load_multi(os.path.join(PFR, "locomo_n1", f))[0]["metrics"]["per_qa"]
        # Gold ids that actually reached the context: ground truth, not a proxy.
        got = mean(len(set(q.get("gold_evidence_ids") or []) &
                       set(q.get("retrieved_evidence_ids") or [])) for q in pq)
        t = TOK.get(("convmem", cond))
        if not t:
            continue
        rows.append({"label": PRETTY.get(cond, cond), "per1k": got / (t / 1000.0),
                     "ours": cond == "syringe"})

    D = pd.DataFrame(rows).sort_values("per1k", ascending=False)
    # mem0/zep/resum store no turn ids, so no gold id CAN match -- a property of
    # those designs, not a retrieval failure. Greyed so the zero is not misread.
    colors = [OURS if o else (MUTED if v == 0 else BASE)
              for o, v in zip(D.ours, D.per1k)]

    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    sns.barplot(data=D, x="per1k", y="label", hue="label", palette=colors,
                legend=False, ax=ax, edgecolor=INK, linewidth=0.7, width=0.72)
    for bar, o in zip(ax.patches, D.ours):
        if o:
            bar.set_linewidth(1.5)

    for tick, o in zip(ax.get_yticklabels(), D.ours):
        if o:
            tick.set_fontweight("bold")
            tick.set_color(OURS)

    ax.set_xlabel("Gold evidence items per 1000 context tokens")
    ax.set_ylabel("")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "fig2_evidence_density")
    return D


# ==========================================================================
# Figure 3 -- value binding
# ==========================================================================
def fig3():
    RX = re.compile(r"'([^']{1,60})'")
    tot, bad = Counter(), Counter()

    for db in (DB_OLD, DB_NEW):
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        labels = {s: (l or "") for s, l in
                  con.execute("select session_id, label from sessions")}
        is_new = db == DB_NEW
        for sid, raw in con.execute(
                "select session_id, fields from spans "
                "where name='agent_exchange' and fields is not null"):
            try:
                d = json.loads(raw)
            except Exception:
                continue
            if (d.get("benchmark") or "") != "cosql":
                continue
            c = condition_of(labels.get(sid, ""))
            if c is None or (c == "syringe") != is_new:
                continue
            ctx = d.get("payload_input") or ""
            for m in RX.finditer(d.get("payload_output") or ""):
                v = m.group(1)
                # Bare numbers match by coincidence in almost any context.
                if not v.strip() or v.strip().isdigit():
                    continue
                tot[c] += 1
                if v not in ctx:
                    bad[c] += 1
        con.close()

    D = pd.DataFrame([{"label": PRETTY.get(c, c),
                       "pct": 100.0 * bad[c] / tot[c],
                       "ours": c == "syringe"}
                      for c in tot if tot[c]]).sort_values("pct")

    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    sns.barplot(data=D, x="pct", y="label", hue="label",
                palette=[OURS if o else BASE for o in D.ours],
                legend=False, ax=ax, edgecolor=INK, linewidth=0.7, width=0.72)
    for bar, o in zip(ax.patches, D.ours):
        if o:
            bar.set_linewidth(1.5)
    for tick, o in zip(ax.get_yticklabels(), D.ours):
        if o:
            tick.set_fontweight("bold")
            tick.set_color(OURS)

    ax.set_xlabel("Unsupported literals (%)")
    ax.set_ylabel("")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "fig3_value_binding")
    return D


# ==========================================================================
# Figure 4 -- LoCoMo per-category
# ==========================================================================
CAT_PRETTY = {"single_hop": "Single-hop", "multi_hop": "Multi-hop",
              "temporal": "Temporal", "open_domain": "Open-domain",
              "adversarial": "Adversarial"}
CAT_ORDER = ["single_hop", "multi_hop", "temporal", "open_domain", "adversarial"]


def fig4_locomo_category():
    """Grouped bars: one group per question type, one bar per condition.

    A single LoCoMo mean hides where systems differ. Adversarial rewards
    ABSTAINING -- the gold answer is "not answerable" -- so a system that
    always produces an answer is penalised there and nowhere else.
    """
    rows = []
    for f in sorted(os.listdir(os.path.join(PFR, "locomo_n1"))):
        if not f.endswith(".json"):
            continue
        cond = cond_from_filename(f)
        pq = load_multi(os.path.join(PFR, "locomo_n1", f))[0]["metrics"]["per_qa"]
        for cat in CAT_ORDER:
            qs = [q for q in pq if q.get("category") == cat]
            if qs:
                rows.append({"condition": cond, "label": PRETTY.get(cond, cond),
                             "category": CAT_PRETTY[cat],
                             "f1": mean(q.get("f1") or 0.0 for q in qs)})
    D = pd.DataFrame(rows)

    # Order conditions by overall mean so the legend reads as a ranking.
    order = (D.groupby("label").f1.mean().sort_values(ascending=False).index.tolist())
    # Ours saturated; baselines share one ramp so no single one competes with it.
    ramp = sns.color_palette("Blues_r", n_colors=len(order) + 2)[:len(order)]
    pal = {}
    i = 0
    for lb in order:
        if lb == "Syringe":
            pal[lb] = OURS
        else:
            pal[lb] = ramp[i]
            i += 1

    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    sns.barplot(data=D, x="category", y="f1", hue="label", hue_order=order,
                order=[CAT_PRETTY[c] for c in CAT_ORDER],
                palette=pal, ax=ax, edgecolor=INK, linewidth=0.45, width=0.82)

    ax.set_xlabel("")
    ax.set_ylabel("Token F1")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=5, frameon=False, fontsize=7.2, loc="upper center",
              bbox_to_anchor=(0.5, 1.20), handlelength=1.1, columnspacing=1.0)
    fig.tight_layout()
    save(fig, "fig4_locomo_by_category")
    return D.pivot_table(index="label", columns="category", values="f1")


if __name__ == "__main__":
    S, TOK = benchmark_scores(), context_tokens()
    d1 = fig1(S, TOK)
    d2 = fig2(TOK)
    d3 = fig3()
    d4 = fig4_locomo_category()

    print("\n--- fig1: mean score across 4 benchmarks ---")
    print(d1[["label", "tokens", "score"]]
          .sort_values("score", ascending=False)
          .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\n--- fig2: gold evidence per 1k context tokens ---")
    print(d2[["label", "per1k"]].to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print("\n--- fig3: unsupported literals (%) ---")
    print(d3[["label", "pct"]].to_string(index=False, float_format=lambda x: f"{x:.1f}"))

    print("\n--- fig4: LoCoMo F1 by question category ---")
    print(d4.round(3).to_string())

    json.dump({"fig1": json.loads(d1.to_json(orient="records")),
               "fig2": json.loads(d2.to_json(orient="records")),
               "fig3": json.loads(d3.to_json(orient="records")),
               "fig4_locomo_by_category": json.loads(d4.to_json())},
              open(os.path.join(HERE, "figure_data.json"), "w"), indent=1)
    print("\nwrote figure_data.json")


