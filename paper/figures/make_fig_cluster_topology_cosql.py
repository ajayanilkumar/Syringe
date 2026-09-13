"""CoSQL-Long cluster-topology figure (session ses_f0de77fc917841bc823d342a5dac2fa1,
label "cosql long · openai · car_1", 33 turns / 11 clusters). See
_jointplot_common.py for the shared renderer and design rationale.
"""
import os
from _jointplot_common import render

HERE = os.path.dirname(os.path.abspath(__file__))
render(
    data_json=f"{HERE}/cluster_topology_cosql_data.json",
    coords_json=f"{HERE}/cluster_topology_cosql_coords.json",
    out_png=f"{HERE}/fig_cluster_topology_cosql.png",
    out_pdf=f"{HERE}/fig_cluster_topology_cosql.pdf",
    legend_loc="upper right",
    legend_anchor=(1.0, 1.0),
)
