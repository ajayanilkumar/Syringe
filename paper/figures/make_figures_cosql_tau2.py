"""CoSQL + tau^2 paper figures. Regenerate:  python make_figures_cosql_tau2.py

Reads notebooks/aaai_evals/results_snapshots/cosql_tau2_agg.json, which is
produced by notebooks/aaai_evals/analyze_cosql_tau2.py directly from the raw
per-task records (never from a runner aggregate).

Fig 3 (cosql_interference): native -> interleaved-long execution accuracy as a
      dumbbell, one row per condition. What the reader needs is how much
      accuracy each condition gives up, which is a length here; the slopegraph
      this replaced was ten crossing lines fighting over label space.
Fig 4 (cosql_win_ledger):   per-task paired margin, Syringe minus each baseline,
      over the 26 CoSQL-Long tasks. Diverging blue/red about a gray zero.
Fig 5 (tau2_fidelity):      graded environment-assertion satisfaction against
      tau^2's all-or-nothing task reward.

Colors: validated palette (dataviz reference instance, light mode). With ten
conditions on one axis, hues are NOT cycled: Syringe takes categorical slot 1
and the nine baselines are a single recessive gray, so identity is carried by
each row's own label rather than by a tenth invented hue.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
AGG = os.path.join(ROOT, "notebooks", "aaai_evals", "results_snapshots",
                   "cosql_tau2_agg.json")

plt.rcParams.update({
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#b9b8b3", "axes.linewidth": 0.6,
    "xtick.color": "#52514e", "ytick.color": "#52514e",
    "axes.labelcolor": "#0b0b0b", "text.color": "#0b0b0b",
    "grid.color": "#e6e5e0", "grid.linewidth": 0.5,
    # the PDFs are vector and ignore dpi; savefig.dpi is what the PNGs get, at
    # 600 so they hold up in a print proof rather than only on screen
    "figure.dpi": 200, "savefig.dpi": 600, "savefig.bbox": "tight",
    "pdf.fonttype": 42, "ps.fonttype": 42,  # embed TrueType, not Type 3
})
COL_W, PAGE_W = 3.3, 7.0

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
RED = "#e34948"
GRAY, GRAY_FILL = "#8d8c87", "#d9d8d3"
INK, TEXT2, MUTED = "#0b0b0b", "#52514e", "#7a7975"
SURFACE = "#ffffff"

ORDER = ["full_history", "recent_history", "sliding_window_k3", "resum",
         "langmem", "llamaindex", "mem0", "amem", "zep", "syringe"]
NICE = {"full_history": "full_history", "recent_history": "recent_history",
        "sliding_window_k3": "window_k3", "resum": "resum", "langmem": "langmem",
        "llamaindex": "llamaindex", "mem0": "mem0", "amem": "amem", "zep": "zep",
        "syringe": "Syringe"}


def _save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"{name}.{ext}"))
    plt.close(fig)
    print("wrote", name + ".pdf/.png")


def _stroke(lw=1.8):
    return [pe.withStroke(linewidth=lw, foreground=SURFACE)]


# --------------------------------------------------------------------------- #
# Fig 3: interference dumbbell
# --------------------------------------------------------------------------- #
def fig_interference(agg):
    """Native -> interleaved-long accuracy, one row per condition.

    A dumbbell, not a slopegraph: with ten conditions the slopegraph is ten
    crossing lines and a label-collision problem, while the quantity the reader
    needs -- how much accuracy each condition gives up -- is a length here, and
    every condition gets its own labelled row.
    """
    c = agg["cosql"]
    rows = sorted(ORDER, key=lambda k: c[k]["long_acc"])  # best at the top
    y = np.arange(len(rows))

    fig, ax = plt.subplots(figsize=(COL_W, 2.9))
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, zorder=0)

    for i, k in enumerate(rows):
        nat, lng = c[k]["native_acc_matched_db"], c[k]["long_acc"]
        is_s = k == "syringe"
        col = BLUE if is_s else GRAY
        if is_s:
            ax.axhspan(i - 0.46, i + 0.46, color="#eaf2fd", zorder=0)
        # the connector is the drop; 2px surface ring keeps the dots off it
        ax.plot([lng, nat], [i, i], color=col, lw=3.2 if is_s else 2.0,
                alpha=1.0 if is_s else 0.32, solid_capstyle="round", zorder=2)
        ax.plot(nat, i, "o", ms=6.0 if is_s else 5.0, color=SURFACE,
                mec=col, mew=1.6 if is_s else 1.2, zorder=4)   # hollow = native
        ax.plot(lng, i, "o", ms=8.0 if is_s else 6.4, color=col,
                mec=SURFACE, mew=1.2, zorder=5)                # solid = long

        ax.annotate(f"{lng:.3f}", (lng, i), xytext=(-7, 0),
                    textcoords="offset points", ha="right", va="center",
                    fontsize=6.4 if is_s else 6.0,
                    color=INK if is_s else MUTED,
                    fontweight="bold" if is_s else "normal", zorder=6)
        ax.annotate(f"$-${abs(c[k]['interference_rel']):.1f}%", (0.622, i),
                    ha="right", va="center", fontsize=6.4 if is_s else 6.0,
                    color=BLUE if is_s else TEXT2,
                    fontweight="bold" if is_s else "normal", zorder=6)

    ax.set_yticks(y)
    ax.set_yticklabels([NICE[k] for k in rows], fontsize=6.6)
    for lbl, k in zip(ax.get_yticklabels(), rows):
        if k == "syringe":
            lbl.set_fontweight("bold")
            lbl.set_color(INK)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.65, len(rows) - 0.35)
    ax.set_xlim(0.374, 0.628)  # left headroom for the lowest value labels
    ax.set_xticks([0.40, 0.45, 0.50, 0.55])
    ax.set_xticklabels(["0.40", "0.45", "0.50", "0.55"])
    ax.set_xlabel("CoSQL execution accuracy")

    # header for the right-hand gutter, parked in the legend band above the axes
    ax.annotate("$\\Delta$ vs. native", (1.0, 1.035), xycoords="axes fraction",
                ha="right", va="bottom", fontsize=6.2, color=TEXT2, zorder=6)

    handles = [
        plt.Line2D([], [], ls="none", marker="o", ms=5.4, mfc=SURFACE,
                   mec=GRAY, mew=1.3, label="native"),
        plt.Line2D([], [], ls="none", marker="o", ms=6.4, color=GRAY,
                   mec=SURFACE, mew=1.0, label="long (4-way interleaved)"),
    ]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.005, 1.0),
              ncol=2, frameon=False, fontsize=6.2, handletextpad=0.35,
              columnspacing=1.0, borderpad=0.0)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    _save(fig, "fig_cosql_interference")


# --------------------------------------------------------------------------- #
# Fig 4: per-task win ledger
# --------------------------------------------------------------------------- #
def fig_win_ledger(agg):
    paired = agg["cosql_paired"]
    opps = [k for k in ORDER if k != "syringe"]
    opps = sorted(opps, key=lambda k: paired[k]["mean_diff"])
    tids = sorted(paired[opps[0]]["per_task_diff"])
    # order tasks by how favourable they are to Syringe on average
    tids = sorted(tids, key=lambda t: np.mean([paired[o]["per_task_diff"][t] for o in opps]))

    M = np.array([[paired[o]["per_task_diff"][t] for t in tids] for o in opps])
    lim = np.abs(M).max()
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "div", [RED, "#f0efec", BLUE])  # diverging pair + neutral gray midpoint

    fig, ax = plt.subplots(figsize=(PAGE_W, 2.35))
    ax.imshow(M, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto",
              interpolation="nearest")
    # 2px surface gap between cells
    ax.set_xticks(np.arange(-0.5, len(tids), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(opps), 1), minor=True)
    ax.grid(which="minor", color=SURFACE, lw=1.4)
    ax.tick_params(which="minor", length=0)

    ax.set_yticks(range(len(opps)))
    ax.set_yticklabels([NICE[o] for o in opps], fontsize=6.6)
    ax.set_xticks([])
    ax.set_xlabel("26 CoSQL-Long tasks (ordered by mean margin)", labelpad=4)

    for i, o in enumerate(opps):
        s = paired[o]
        star = "*" if s["p_perm"] < 0.05 else ""
        ax.annotate(f'{s["wins"]}–{s["losses"]}   {s["mean_diff"]:+.3f}{star}',
                    (len(tids) - 0.3, i), va="center", ha="left", fontsize=6.4,
                    color=INK, annotation_clip=False)
    ax.annotate("W–L   mean Δ", (len(tids) - 0.3, -1.05), va="center",
                ha="left", fontsize=6.2, color=TEXT2, annotation_clip=False)

    sm = matplotlib.cm.ScalarMappable(
        cmap=cmap, norm=matplotlib.colors.Normalize(-lim, lim))
    cb = fig.colorbar(sm, ax=ax, fraction=0.028, pad=0.135, aspect=13)
    cb.set_label("Syringe − baseline exec. acc.", fontsize=6.4)
    cb.ax.tick_params(labelsize=6)
    cb.outline.set_visible(False)

    ax.set_title("Per-task margin on CoSQL-Long: Syringe minus each baseline",
                 loc="left", pad=12, fontsize=8)
    for s in ax.spines.values():
        s.set_visible(False)
    _save(fig, "fig_cosql_win_ledger")


# --------------------------------------------------------------------------- #
# Fig 5: tau^2 assertion-level fidelity vs all-or-nothing task reward
# --------------------------------------------------------------------------- #
def fig_tau2_fidelity(agg):
    """Two measures, one question: does better per-assertion fidelity convert?

    x is graded (fraction of individual environment assertions satisfied);
    y is the tau^2 task reward, which is a product over the task's reward basis
    and therefore all-or-nothing. Syringe sits furthest right -- it puts the
    environment into the asserted state more often than any baseline -- without
    that advantage surviving the conjunction.
    """
    t = agg["tau2"]
    # count assertions belonging to simulations that crashed before scoring as
    # unmet rather than absent, so every condition shares one denominator
    n_env = max(t[c]["n_env_assertions"] for c in ORDER)
    X = {c: t[c]["env_assert_rate"] * t[c]["n_env_assertions"] / n_env for c in ORDER}
    Y = {c: t[c]["reward_strict"] for c in ORDER}

    fig, ax = plt.subplots(figsize=(COL_W, 2.5))
    ax.set_axisbelow(True)
    ax.grid(True, zorder=0)

    for c in ORDER:
        if c == "syringe":
            continue
        ax.plot(X[c], Y[c], "o", ms=6.5, color=GRAY, alpha=0.8, mec=SURFACE,
                mew=1.0, zorder=3)
    ax.plot(X["syringe"], Y["syringe"], "o", ms=9.5, color=BLUE, mec=SURFACE,
            mew=1.2, zorder=5)

    # label every point; the cluster near x=0.43-0.46 is tight, so offsets are
    # set per point (dx, dy, horizontal alignment) rather than by a blanket rule
    place = {
        "langmem":           (8, 0, "left"),
        "llamaindex":        (-8, 0, "right"),
        "resum":             (-8, 3, "right"),
        "amem":              (0, 9, "center"),
        "zep":               (-8, -2, "right"),
        "mem0":              (-9, -3, "right"),
        "full_history":      (8, -1, "left"),
        "sliding_window_k3": (0, -12, "center"),
        "recent_history":    (0, 9, "center"),
        "syringe":           (11, -2, "left"),
    }
    for c in ORDER:
        is_s = c == "syringe"
        dx, dy, ha = place[c]
        ax.annotate(NICE[c], (X[c], Y[c]), xytext=(dx, dy),
                    textcoords="offset points", ha=ha, va="center",
                    fontsize=6.5 if is_s else 6.0,
                    color=INK if is_s else MUTED,
                    fontweight="bold" if is_s else "normal", zorder=7,
                    path_effects=_stroke(2.2))

    ax.set_xlabel("environment assertions satisfied (graded)")
    ax.set_ylabel("task reward (all-or-nothing)")
    ax.set_xlim(0.235, 0.575)
    ax.set_ylim(0.075, 0.285)
    ax.set_title("$\\tau^2$-bench: graded fidelity does not convert to task reward",
                 loc="left", pad=6, fontsize=8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    _save(fig, "fig_tau2_fidelity")


if __name__ == "__main__":
    with open(AGG) as fh:
        agg = json.load(fh)
    fig_interference(agg)
    fig_win_ledger(agg)
    fig_tau2_fidelity(agg)
