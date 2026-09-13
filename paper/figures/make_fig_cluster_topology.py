"""LoCoMo cluster-topology figure. See _jointplot_common.py for the shared
renderer and design rationale (KDE contour fills + scatter + marginal
densities, single-column sizing, validated blue/yellow/red palette).
"""
import os
from _jointplot_common import render

HERE = os.path.dirname(os.path.abspath(__file__))
render(
    data_json=f"{HERE}/cluster_topology_data.json",
    coords_json=f"{HERE}/cluster_topology_coords.json",
    out_png=f"{HERE}/fig_cluster_topology.png",
    out_pdf=f"{HERE}/fig_cluster_topology.pdf",
    legend_loc="upper left",
)
