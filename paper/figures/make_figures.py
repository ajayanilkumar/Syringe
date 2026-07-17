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


# ---- Fig: architecture (two-column figure*, write path / 3-tier graph / read path)

def fig_architecture():
    import matplotlib.patches as mpatches
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    BLUE, AQUA, VIOLET = "#2a78d6", "#1baf7a", "#4a3aa7"
    RED, INK, MUT, LINE = "#e34948", "#0b0b0b", "#52514e", "#b9b8b3"
    FILL = {"blue": "#e8f1fb", "aqua": "#e4f6ef", "violet": "#ebe8f8",
            "gray": "#f2f1ee", "red": "#fdecec"}

    fig, ax = plt.subplots(figsize=(7.0, 4.1))
    ax.set_xlim(0, 100); ax.set_ylim(0, 58); ax.axis("off")

    def box(x, y, w, h, text, edge, fill, fs=6.6, bold=False, title=None):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4",
                                    fc=fill, ec=edge, lw=1.0, zorder=2))
        if title:
            ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top",
                    fontsize=fs, color=INK, fontweight="bold", zorder=3)
            ax.text(x + w / 2, y + h - 4.4, text, ha="center", va="top",
                    fontsize=fs - 0.8, color=MUT, zorder=3)
        else:
            ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                    fontsize=fs, color=INK, zorder=3,
                    fontweight="bold" if bold else "normal")

    def arrow(x1, y1, x2, y2, color=MUT, style="-|>", lw=1.1):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                     mutation_scale=9, color=color, lw=lw,
                                     zorder=1, shrinkA=2, shrinkB=2))

    # ---------- left column: WRITE PATH (ingest, per completed exchange)
    ax.text(16, 56.5, "WRITE PATH · inject", fontsize=7.4,
            fontweight="bold", color=BLUE, ha="center")
    ax.text(16, 54.6, "once per completed exchange", fontsize=5.8,
            color=MUT, ha="center")
    box(3, 47.5, 26, 6.5, "user msg + agent/tool steps + reply",
        BLUE, FILL["blue"], title="Exchange")
    box(3, 37.5, 26, 7.5, "cluster assign · resolve ellipsis\nNER · turn summary",
        BLUE, FILL["blue"], title="Stage A  (1 LLM call)")
    box(3, 29.5, 26, 5.5, "embed resolved text ·\nlink top-M similar prior turns",
        BLUE, FILL["blue"], fs=6.2)
    box(3, 21.5, 26, 5.5, "Stage B rolling cluster summary\n(periodic full re-read)",
        BLUE, FILL["blue"], fs=6.2)
    arrow(16, 47.5, 16, 45.3, BLUE); arrow(16, 37.5, 16, 35.3, BLUE)
    arrow(16, 29.5, 16, 27.3, BLUE)

    # ---------- middle: THREE-TIER GRAPH
    ax.text(50, 56.5, "MEMORY GRAPH", fontsize=7.4,
            fontweight="bold", color=INK, ha="center")
    box(36, 42, 28, 9, "rolling summaries + membership\n(the routing unit)",
        VIOLET, FILL["violet"], title="Tier 1 · TopicClusters")
    box(36, 28.5, 28, 10, "verbatim + resolved text · entities\nreference links · linked-list spine",
        AQUA, FILL["aqua"], title="Tier 2 · TurnNodes")
    box(36, 15, 28, 10, "raw tool outputs (full rows/JSON)\nschema · lineage · compact repr",
        RED, FILL["red"], title="Tier 3 · ArtifactNodes")
    ax.text(50, 13.4, "activates iff a tool message is present\n— dormant on pure conversation",
            fontsize=5.4, color=MUT, ha="center", style="italic")
    arrow(50, 42, 50, 38.7, MUT, style="<|-|>"); arrow(50, 28.5, 50, 25.2, MUT, style="<|-|>")
    arrow(29, 41, 36, 44, BLUE); arrow(29, 33, 36, 33, BLUE); arrow(29, 24.5, 36, 19, BLUE)

    # ---------- right column: READ PATH (draw, once per turn)
    ax.text(83, 56.5, "READ PATH · draw", fontsize=7.4,
            fontweight="bold", color=AQUA, ha="center")
    ax.text(83, 54.6, "once per turn; stale only after ingest", fontsize=5.8,
            color=MUT, ha="center")
    box(71, 49, 24, 5, "query → resolve + route\n(1 LLM call over cluster summaries)",
        AQUA, FILL["aqua"], fs=6.0)
    box(71, 42, 24, 5, "hybrid select: semantic + BM25\nshortlist → LLM turn selector",
        AQUA, FILL["aqua"], fs=6.0)
    box(71, 35, 24, 5, "expand: temporal adjacency\n+ reference-link traversal",
        AQUA, FILL["aqua"], fs=6.0)
    box(71, 28, 24, 5, "rank: cosine, length-damped,\nentity-boosted",
        AQUA, FILL["aqua"], fs=6.0)
    box(71, 21, 24, 5, "budget fill to B tokens\n(deterministic — no LLM)",
        AQUA, FILL["aqua"], fs=6.0, bold=False)
    box(71, 11, 24, 7.5, "retrieved turns · artifact\nfragments · recent  (≤ B tok)",
        INK, FILL["gray"], title="Dose")
    for y1, y2 in [(49, 47.2), (42, 40.2), (35, 33.2), (28, 26.2), (21, 18.8)]:
        arrow(83, y1, 83, y2, AQUA)
    arrow(64, 46.5, 71, 51, VIOLET)   # clusters -> router
    arrow(64, 33.5, 71, 44, AQUA)     # turns -> selector
    arrow(64, 20, 71, 23.5, RED)      # artifacts -> budget/fragments

    # ---------- harness boundary strip (bottom)
    box(3, 3, 92, 6, "", LINE, "#fafaf8")
    ax.text(49, 7.2, "HARNESS (per benchmark)", fontsize=6.4,
            fontweight="bold", color=MUT, ha="center")
    ax.text(49, 5.4, "verbatim recent window (threaded tool_call ids) — its turns passed as "
                     "exclude_turn_ids so the prompt never shows a turn twice",
            fontsize=5.4, color=MUT, ha="center")
    ax.text(49, 3.6, "eager ingest on exchange completion · dose cached until the next ingest",
            fontsize=5.4, color=MUT, ha="center")
    arrow(16, 21.5, 12, 9, BLUE)      # harness -> ingest
    arrow(83, 11, 88, 9.2, AQUA)      # dose -> harness prompt

    _save(fig, "fig_architecture")
