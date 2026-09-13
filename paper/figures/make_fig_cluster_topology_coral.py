"""CORAL cluster-topology figure (session ses_65d64deaf5cf4b2d9b0aa6c4e38be15c,
label "coral · syringe", 53 turns / 7 clusters). See _jointplot_common.py for
the shared renderer and design rationale.
"""
import os
from _jointplot_common import render

HERE = os.path.dirname(os.path.abspath(__file__))
render(
    data_json=f"{HERE}/cluster_topology_coral_data.json",
    coords_json=f"{HERE}/cluster_topology_coral_coords.json",
    out_png=f"{HERE}/fig_cluster_topology_coral.png",
    out_pdf=f"{HERE}/fig_cluster_topology_coral.pdf",
    legend_loc="lower right",
    legend_anchor=(1.0, 0.0),
)
