"""Paper figures (AAAI single-column, 3.3in). Regenerate:  python make_figures.py

Fig 1 (coral_recall):    retrieval recall by condition on CORAL under 4-way
                         interleaving — from results/coral_spike*.json (n=64
                         spike; regenerated from the T4 final run).
Fig 2 (token_divergence): avg prompt tokens vs accumulated sessions N — from
                         the 2026-06-2x measured convmem diagnostic runs
                         (EXPERIMENTS.md); regenerated from the T3 final run.

Colors: validated palette (dataviz reference instance). Fig 1 uses a single-hue
sequential ramp (k is ordered); Fig 2 uses the fixed categorical order with
direct end-labels so identity is never color-alone.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))

# ---- shared style (print, single column) -----------------------------------
plt.rcParams.update({
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#b9b8b3", "axes.linewidth": 0.6,
    "xtick.color": "#52514e", "ytick.color": "#52514e",
    "axes.labelcolor": "#0b0b0b", "text.color": "#0b0b0b",
    "grid.color": "#e6e5e0", "grid.linewidth": 0.5,
    "figure.dpi": 200, "savefig.bbox": "tight",
})
COL_W = 3.3  # AAAI column width (in)

# validated categorical order (dataviz reference palette, light mode)
CAT = {"blue": "#2a78d6", "aqua": "#1baf7a", "yellow": "#eda100",
       "green": "#008300", "violet": "#4a3aa7", "red": "#e34948"}
# single-hue sequential ramp (blue, light->dark) for the ordered k levels
SEQ3 = ["#9ec4ec", "#5495dd", "#1d5da8"]
TEXT2 = "#52514e"


def _save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"{name}.{ext}"))
    plt.close(fig)
    print("wrote", name + ".pdf/.png")


# ---- Fig 1: CORAL recall by condition ---------------------------------------

def fig_coral():
    rows = {}
    for p in ("coral_spike.json", "coral_spike_syringe.json",
              "coral_spike_noent.json"):
        for r in json.load(open(os.path.join(ROOT, "results", p))):
            rows[r["condition"]] = r["recall"]
    order = ["recent_window", "full_history", "raw", "gold_rewrite",
             "syringe", "syringe_no_entities"]
    labels = ["recent\nwindow", "full\nhistory", "raw\nquestion",
              "gold\nrewrite", "Syringe", "Syringe\n(resolve only)"]
    ks = ["5", "10", "20"]

    fig, ax = plt.subplots(figsize=(COL_W, 2.1))
    x = range(len(order))
    bw = 0.26
    for i, k in enumerate(ks):
        vals = [rows[c][k] for c in order]
        pos = [xi + (i - 1) * (bw + 0.015) for xi in x]  # 2px-ish gap between bars
        bars = ax.bar(pos, vals, width=bw, color=SEQ3[i],
                      label=f"recall@{k}", zorder=3)
        if k == "10":  # selective direct labels: headline series only
            import matplotlib.patheffects as pe
            for b, v in zip(bars, vals):
                ax.annotate(f"{v:.2f}", (b.get_x() + b.get_width() / 2, v),
                            ha="center", va="bottom", fontsize=6, color="#0b0b0b",
                            xytext=(-1, 1.5), textcoords="offset points", zorder=6,
                            path_effects=[pe.withStroke(linewidth=1.6,
                                                        foreground="white")])
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylabel("recall@k (gold passages)")
    ax.set_ylim(0, 0.72)
    ax.yaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=3, loc="upper left",
              handlelength=1.0, columnspacing=1.0)
    _save(fig, "fig_coral_recall")


# ---- Fig 2: token divergence vs N -------------------------------------------

# Measured convmem diagnostic runs (EXPERIMENTS.md 2026-06-20/21/22, LoCoMo
# interleave, MAX_QA=40). DRAFT: regenerated from the T3 final run.
TOKENS = {  # condition -> (N=1, N=3, N=6)
    "full_history":   (2377, 6672, 12529),
    "recent_history": (2377, 3949, 3961),
    "langmem":        (2325, 3612, 3486),
    "resum":          (2449, 62, 51),
    "mem0":           (485, 452, 502),
    "syringe":        (1182, 1333, 1440),
}
COLORS = {"full_history": CAT["blue"], "recent_history": CAT["aqua"],
          "langmem": CAT["yellow"], "resum": CAT["green"],
          "mem0": CAT["violet"], "syringe": CAT["red"]}
NICE = {"full_history": "full history", "recent_history": "recent window",
        "langmem": "LangMem", "resum": "ReSum", "mem0": "Mem0",
        "syringe": "Syringe"}
# manual end-label y positions (log space) to avoid collisions
LABEL_Y = {"full_history": 12529, "recent_history": 4400, "langmem": 2800,
           "resum": 51, "mem0": 430, "syringe": 1350}


def fig_tokens():
    Ns = [1, 3, 6]
    fig, ax = plt.subplots(figsize=(COL_W, 2.1))
    for cond, ys in TOKENS.items():
        emph = cond == "syringe"
        ax.plot(Ns, ys, color=COLORS[cond], linewidth=1.9 if emph else 1.4,
                marker="o", markersize=3.4 if emph else 2.8, zorder=4 if emph else 3)
        ax.annotate(NICE[cond], (6, LABEL_Y[cond]), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=6.8,
                    color="#0b0b0b" if emph else TEXT2,
                    fontweight="bold" if emph else "normal")
    ax.set_yscale("log")
    ax.set_xticks(Ns)
    ax.set_xlabel("accumulated sessions N")
    ax.set_ylabel("avg prompt tokens per QA")
    ax.set_xlim(0.8, 7.9)  # room for end labels
    ax.yaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)
    _save(fig, "fig_token_divergence")


if __name__ == "__main__":
    fig_coral()
    fig_tokens()
