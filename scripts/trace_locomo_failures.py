"""Trace WHERE in the cascade a LoCoMo draw lost its gold evidence.

Joins the scored per-QA records against the observability store's cascade_trace
so each failure is attributed to the stage that dropped the gold turn, rather
than guessed at from the final dose. The cascade is:

    routing -> cluster_turn_ids   (gold's cluster reachable at all?)
            -> shortlist_turn_ids (survived the hybrid threshold?)
            -> selected_turn_ids  (the LLM selector kept it?)
            -> narrator_kept      (the narrator kept it?)

Gold is expressed as dia_ids ("D2:8"); the trace speaks turn_ids. The per-QA
record carries gold_turn_ids (the graph ids for that question's gold), which is
what makes the join possible.
"""
from __future__ import annotations
import json, glob, sqlite3, sys, collections

DB = "runs/v2/syringe_home/observability.db"
SID = "ses_0f7576ca5cdb45af9f6d11417db8140d"

ck = [f for f in glob.glob("runs/v2/results/convmem/*qa199.jsonl")
      if not f.endswith(".qa.jsonl")][0]
per = json.loads(open(ck).readline())["metrics"]["per_qa"]

con = sqlite3.connect(DB)
draws = {}
for q, ct, ref in con.execute(
        "SELECT query, cascade_trace, referenced_turn_ids FROM draws WHERE session_id=?", (SID,)):
    try:
        draws[q.strip()] = (json.loads(ct or "{}"), json.loads(ref or "[]"))
    except json.JSONDecodeError:
        pass

STAGES = ["never_ingested", "routing", "shortlist", "selector", "narrator", "reached_agent"]

def attribute(gold_ids, tr, ref):
    """First stage at which the gold turn is absent."""
    if not gold_ids:
        return "no_gold"
    cl = set(tr.get("cluster_turn_ids") or [])
    sl = set(tr.get("shortlist_turn_ids") or [])
    se = set(tr.get("selected_turn_ids") or [])
    nk = set(tr.get("narrator_kept_turn_ids") or [])
    g = set(gold_ids)
    if not (g & cl): return "routing"
    if not (g & sl): return "shortlist"
    if not (g & se): return "selector"
    if nk and not (g & nk): return "narrator"
    return "reached_agent"

rows = []
for q in per:
    key = (q.get("question") or "").strip()
    if key not in draws:
        continue
    tr, ref = draws[key]
    gold = q.get("gold_turn_ids") or []
    rows.append((q.get("category"), (q.get("f1") or 0), (q.get("recall_at_k") or 0),
                 attribute(gold, tr, ref), q, tr))

print(f"joined {len(rows)}/{len(per)} QA to their cascade trace\n")

# --- where do FAILURES lose the gold? ---
print("FAILING QA (f1=0) — stage at which gold was lost")
cats = ["single_hop", "multi_hop", "temporal", "open_domain", "adversarial"]
hdr = f"{'category':<13}" + "".join(f"{s:>15}" for s in STAGES)
print(hdr); print("-" * len(hdr))
tot = collections.Counter()
for c in cats:
    f = [r for r in rows if r[0] == c and r[1] == 0]
    cnt = collections.Counter(r[3] for r in f)
    tot.update(cnt)
    print(f"{c:<13}" + "".join(f"{cnt.get(s,0):>15}" for s in STAGES) + f"   (n={len(f)})")
print("-" * len(hdr))
print(f"{'TOTAL':<13}" + "".join(f"{tot.get(s,0):>15}" for s in STAGES))

# --- contrast: where do SUCCESSES have their gold? ---
print("\nSUCCEEDING QA (f1>0) for contrast")
s = collections.Counter(r[3] for r in rows if r[1] > 0)
print("  " + "  ".join(f"{k}={v}" for k, v in s.most_common()))
json.dump([{"category": r[0], "f1": r[1], "recall": r[2], "lost_at": r[3],
            "question": r[4]["question"]} for r in rows],
          open("runs/v2/results/locomo_failure_attribution.json", "w"), indent=1)
print("\nwrote runs/v2/results/locomo_failure_attribution.json")
