"""Pull one session's turns + final cluster snapshot from the repo's own
.syringe/observability.db into the same {"turns":[...], "clusters":[...]}
shape as the earlier LoCoMo pull, so the same build/render pipeline works
unmodified on CORAL / CoSQL sessions.
"""
import json, sqlite3, sys

DB = "/Users/anilrao/Documents/GitHub/Syringe/.syringe/observability.db"
SESSION_ID = sys.argv[1]
OUT = sys.argv[2]

con = sqlite3.connect(DB)
con.row_factory = sqlite3.Row

turns = [dict(r) for r in con.execute(
    "SELECT * FROM turns WHERE session_id=? ORDER BY turn_id", (SESSION_ID,))]

snap_row = con.execute(
    "SELECT clusters FROM snapshots WHERE session_id=? ORDER BY turn_count DESC LIMIT 1",
    (SESSION_ID,)).fetchone()
clusters = json.loads(snap_row[0]) if snap_row else []

json.dump({"turns": turns, "clusters": clusters}, open(OUT, "w"))
print(f"wrote {OUT}: {len(turns)} turns, {len(clusters)} clusters")
for c in sorted(clusters, key=lambda c: -c["turn_count"])[:6]:
    print(f"  {c['cluster_id']:>12s}  n={c['turn_count']:3d}  {c['label']!r}")
