"""Shared renderer: seaborn JointGrid style (KDE contour fills + scatter +
marginal densities) for a pulled Syringe session -- used by all three
cluster-topology figures (LoCoMo / CORAL / CoSQL) so they stay visually
consistent. See make_fig_cluster_topology.py for the full design rationale.
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import seaborn as sns

# light blue / yellow / light red -- validated (scripts/validate_palette.js):
# ALL CHECKS PASS at the all-pairs gate (worst CVD 13.1, worst normal-vision
# 17.9). 3 is the documented cap for all-pairs categorical use.
PALETTE = ["#5f99e0", "#eda100", "#e65e5d"]   # light blue, yellow, light red


def clean_label(c, maxlen=20):
    s = c["summary"].split(":")[0].strip()
    s = s.split(". ")[0].strip()
    if len(s) > maxlen:
        s = s[: maxlen - 1].rsplit(" ", 1)[0] + "…"
    return s


def render(data_json, coords_json, out_png, out_pdf, top_n=3, maxlen=20,
           legend_loc="upper left", legend_anchor=None, levels=8, thresh=0.08):
    raw = json.load(open(data_json))
    proj = json.load(open(coords_json))

    turns = raw["turns"]
    clusters_meta = {c["cluster_id"]: c for c in raw["clusters"]}
    coords = np.array(proj["coords"])
    tid_to_idx = {tid: i for i, tid in enumerate(proj["turn_ids"])}

    sizes = sorted(clusters_meta.values(), key=lambda c: -c["turn_count"])
    top_clusters = sizes[:top_n]

    cluster_color = {}
    cluster_label = {}
    for i, c in enumerate(top_clusters):
        cluster_color[c["cluster_id"]] = PALETTE[i]
        cluster_label[c["cluster_id"]] = f"{clean_label(c, maxlen)} ({c['turn_count']})"

    rows = []
    for c in top_clusters:
        cid = c["cluster_id"]
        for tid in c["turn_ids"]:
            if tid in tid_to_idx:
                idx = tid_to_idx[tid]
                rows.append({"x": coords[idx, 0], "y": coords[idx, 1],
                             "cluster": cluster_label[cid]})
    df = pd.DataFrame(rows)
    hue_order = [cluster_label[c["cluster_id"]] for c in top_clusters]
    palette = {cluster_label[c["cluster_id"]]: cluster_color[c["cluster_id"]] for c in top_clusters}

    sns.set_style("darkgrid")

    g = sns.JointGrid(data=df, x="x", y="y", hue="cluster", hue_order=hue_order,
                       palette=palette, height=3.6, ratio=4, space=0.15)
    g.plot_joint(sns.kdeplot, fill=True, alpha=0.45, levels=levels, thresh=thresh,
                 warn_singular=False)
    g.plot_joint(sns.scatterplot, s=16, alpha=0.85, edgecolor="white", linewidth=0.3,
                 legend=False)
    g.plot_marginals(sns.kdeplot, fill=True, alpha=0.55, warn_singular=False)

    g.ax_joint.set_xlabel("t-SNE 1", fontsize=9)
    g.ax_joint.set_ylabel("t-SNE 2", fontsize=9)
    g.ax_joint.tick_params(labelsize=7)
    g.ax_joint.set_xticklabels([])
    g.ax_joint.set_yticklabels([])

    legend = g.ax_joint.get_legend()
    if legend is not None:
        legend.remove()
        kwargs = dict(borderaxespad=0.3)
        if legend_anchor is not None:
            kwargs["bbox_to_anchor"] = legend_anchor
            kwargs["borderaxespad"] = 0.0
        g.ax_joint.legend(handles=legend.legend_handles,
                           labels=[t.get_text() for t in legend.get_texts()],
                           title="cluster", loc=legend_loc, fontsize=6.5,
                           title_fontsize=7.5, framealpha=0.9, **kwargs)
        g.ax_joint.get_legend()._legend_box.align = "left"

    g.figure.set_dpi(600)
    g.figure.savefig(out_png, dpi=600)
    g.figure.savefig(out_pdf)
    print("wrote", out_png)
    print("wrote", out_pdf)
