"""Generate notebooks/aaai_evals/A7_reingest_gap_report.ipynb."""
import json, os

C = []
def md(s): C.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)})
def code(s): C.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                       "outputs": [], "source": s.strip("\n").splitlines(keepends=True)})

md("""
# A7 · Re-ingest on local e2b + stage-attributed gap report

Everything here runs on the **local gemma-4 / bge stack**. Cost: **$0**. No OpenAI key is read.

The point of this notebook is not another accuracy number. It is to answer *where the new
architecture still loses the gold turn*, and to attribute every miss to **one cascade stage**,
because the four stages have opposite fixes:

| stage | what it means | the fix |
|---|---|---|
| `routing` | gold turn's cluster was never routed to | cluster summaries / router prompt |
| `shortlist` | cluster routed, hybrid shortlist dropped it | embeddings, BM25 weight, `turn_shortlist_cap` |
| `selector` | shortlisted, the LLM didn't pick it | selector prompt |
| `floor` | selected, cut by `turn_select_min_similarity` | lower the floor |
| `narrator` | survived selection, narrator omitted it | narrator prompt / budget |
| `hit` | in the dose | — |

Run order: **§2 ingest cells one at a time** (they checkpoint and resume), then **§3-§5 analysis**,
which is offline and re-runnable in seconds.
""")

md("## §0 · Preflight")

code("""
import os, sys, json, time, subprocess, sqlite3, textwrap
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path.cwd()
while not (REPO / "syringe").is_dir() and REPO != REPO.parent:
    REPO = REPO.parent
os.chdir(REPO); sys.path.insert(0, str(REPO))
PY = str(REPO / ".venv" / "bin" / "python")
DB = REPO / ".syringe" / "observability.db"

# Local stack. Set BEFORE anything imports an LLM/embedding factory.
os.environ["SYRINGE_LLM_PROVIDER"]   = "gguf"
os.environ["SYRINGE_SUMMARY_MODEL"]  = "gemma-4-e2b-it-qat-q4_0.gguf"
os.environ["SYRINGE_REASONING_MODEL"]= "gemma-4-e2b-it-qat-q4_0.gguf"
os.environ["SYRINGE_AGENT_MODEL"]    = "gemma-4-e2b-it-qat-q4_0.gguf"
os.environ["SYRINGE_LOCAL_EMBED"]    = "models/bge-base-en-v1.5"
os.environ["SYRINGE_OBSERVE"]        = "1"
os.environ.pop("OPENAI_API_KEY", None)          # make an accidental API call fail loudly

ok = True
for p in ["models/gemma-4-e2b-it-qat-q4_0.gguf", "models/bge-base-en-v1.5",
          "data/coral", "data/cosql_dataset", "data/convmem/locomo10.json"]:
    hit = (REPO / p).exists(); ok &= hit
    print(f"  {'OK ' if hit else 'MISSING'}  {p}")
try:
    import llama_cpp; print("  OK       llama_cpp", llama_cpp.__version__)
except Exception as e:
    ok = False; print("  MISSING  llama_cpp:", e)

from syringe.core.config import SyringeConfig
import dataclasses
cfg = SyringeConfig()
print(f"\\nconfig: {len(dataclasses.fields(cfg))} fields")
print("LLM stages:", {k: getattr(cfg, k) for k in
      ["generate_summaries","llm_cluster_assignment","extract_facts_llm",
       "use_fact_links","use_narrator","completeness_check"]})
print("narrowing:", {k: getattr(cfg, k) for k in
      ["route_max_clusters","turn_select_min_similarity","turn_select_top_k",
       "adjacency_expand_k","link_traversal_hops"]})
assert ok, "preflight failed - fix the MISSING rows above before ingesting"
RUN_T0 = time.time()      # everything recorded after this belongs to THIS re-ingest
print("\\nRUN_T0 =", RUN_T0)
""")

md("""
## §1 · What we are about to spend

Ingest is the expensive half and it is **query-independent** — a session is ingested once and
every probe afterwards reads the same graph. At ~13-18 s/turn on e2b:

| cell | dataset | turns | est. wall time |
|---|---|---|---|
| §2.1 | CORAL G1 + G4 (3 sessions x group 4) | ~100 | **~30 min** |
| §2.2 | CoSQL **long** (interleaved, 26 tasks) | ~1300 | **~5 h** |
| §2.3 | LoCoMo **interleave** N=3 | ~900 | **~4 h** |
| §2.4 | CoSQL native (293 tasks) | ~1500 | **~6 h** |

Run §2.1 first — it is the cheap one and it proves the whole pipeline before you commit a night
to §2.2-§2.4. Every runner takes `--resume`, so an interrupted cell restarts where it stopped.
""")

md("## §2 · Ingest (run these one at a time)")

code("""
def run(cmd, log):
    \"\"\"Stream a runner to screen AND to a log file, so an overnight cell is
    diagnosable after the fact even if the notebook output is cleared.\"\"\"
    log = REPO / "results" / "logs" / log
    log.parent.mkdir(parents=True, exist_ok=True)
    print("$", " ".join(cmd), "\\n  log ->", log)
    t0 = time.time()
    with open(log, "w") as fh:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, bufsize=1, env={**os.environ})
        for line in p.stdout:
            fh.write(line); fh.flush()
            print(line, end="")
    rc = p.wait()
    print(f"\\n--- exit {rc} in {(time.time()-t0)/60:.1f} min ---")
    return rc

# Result paths. CORAL takes --out; the other two checkpoint to a path they choose,
# so we derive/scrape it instead of inventing one that would silently read nothing.
E2B          = "gemma-4-e2b-it-qat-q4_0.gguf"
CORAL_G1     = REPO / "results" / "reingest" / "coral_g1.json"
CORAL_G4     = REPO / "results" / "reingest" / "coral_g4.json"
COSQL_LONG   = REPO / "results" / f"cosql_long_{E2B}.jsonl"
COSQL_NATIVE = REPO / "results" / f"cosql_native_{E2B}.jsonl"

def locomo_ckpt():
    log = REPO / "results" / "logs" / "reingest_locomo.log"
    if not log.exists():
        return None
    for line in log.read_text().splitlines():
        if "ckpt=" in line:
            return Path(line.split("ckpt=", 1)[1].split()[0])
    return None
""")

md("### §2.1 · CORAL (G1 + G4) — start here")
code("""
run([PY, "scripts/run_coral.py", "--provider", "gguf", "--observe", "--resume",
     "--conditions", "syringe,gold_rewrite", "--sessions", "3", "--group-size", "1",
     "--out", "results/reingest/coral_g1.json"], "reingest_coral_g1.log")
""")
code("""
run([PY, "scripts/run_coral.py", "--provider", "gguf", "--observe", "--resume",
     "--conditions", "syringe,gold_rewrite", "--sessions", "3", "--group-size", "4",
     "--out", "results/reingest/coral_g4.json"], "reingest_coral_g4.log")
""")

md("### §2.2 · CoSQL long (the interleaved one)")
code("""
# run_cosql has no --out: it checkpoints to results/cosql_{mode}_{model}.jsonl,
# which is also what makes the cell resumable. Re-running skips finished tasks.
run([PY, "scripts/run_cosql.py", "--provider", "gguf", "--observe",
     "--mode", "long", "--tasks", "26", "--conditions", "syringe",
     "--model", E2B], "reingest_cosql_long.log")
print("->", COSQL_LONG)
""")

md("### §2.3 · LoCoMo interleave")
code("""
# run_convmem_local picks its own run_id and prints "ckpt=<path>"; we scrape that
# from the log rather than guessing, so the analysis reads the file this run wrote.
run([PY, "scripts/run_convmem_local.py", "--provider", "gguf", "--observe",
     "--dataset", "locomo", "--mode", "interleave", "--n-grid", "3",
     "--conditions", "syringe", "--max-qa", "40", "--max-turns", "60"],
    "reingest_locomo.log")
print("->", locomo_ckpt())
""")

md("### §2.4 · CoSQL native (optional; run last)")
code("""
run([PY, "scripts/run_cosql.py", "--provider", "gguf", "--observe",
     "--mode", "native", "--tasks", "293", "--conditions", "syringe",
     "--model", E2B], "reingest_cosql_native.log")
print("->", COSQL_NATIVE)
""")

md("""
## §3 · Load this run's draws

Offline from here down — no model, no API. We take only draws recorded after `RUN_T0`, so the
older pre-redesign syringe sessions already in the DB cannot contaminate the report.
""")

code("""
def load_draws(since=None):
    since = RUN_T0 if since is None else since
    con = sqlite3.connect(DB); con.row_factory = sqlite3.Row
    rows = con.execute(\"\"\"
        SELECT d.*, s.label FROM draws d JOIN sessions s USING(session_id)
        WHERE d.created_at >= ? ORDER BY d.created_at\"\"\", (since,)).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        for k in ("cascade_trace", "referenced_turn_ids", "referenced_artifact_ids",
                  "routed_clusters", "scored_turns", "query_entities", "dose_sections"):
            v = d.get(k)
            if isinstance(v, str):
                try: d[k] = json.loads(v)
                except Exception: pass
        out.append(d)
    con.close()
    return out

D = load_draws()
print(f"{len(D)} draws since RUN_T0")
if not D:
    print("\\nNothing recorded yet - run a §2 cell first. Falling back to ALL syringe draws "
          "so the analysis below can be smoke-tested against the old architecture.")
    D = [d for d in load_draws(0) if "syringe" in (d.get("label") or "").lower()
         or (d.get("label") or "").endswith("gguf")]
    print(f"  fallback: {len(D)} draws")
pd.Series([d["label"] for d in D]).value_counts()
""")

md("""
## §4 · Dose size — did the narrowing actually hold?

The pre-redesign measurement was 3.8-3.9x dose inflation on CoSQL/CORAL and 94% surplus on
LoCoMo: tiers 1-2 narrowed correctly and the dose then re-expanded. These are the numbers that
say whether that is fixed.
""")

code("""
rows = []
for d in D:
    tr = d.get("cascade_trace") or {}
    def n(k):
        v = tr.get(k)
        return len(v) if isinstance(v, list) else np.nan
    rows.append(dict(
        label=d["label"], clusters=len(d.get("routed_clusters") or []),
        routed_via=d.get("routed_via"),
        cluster_turns=n("cluster_turn_ids"), shortlist=n("shortlist_turn_ids"),
        selector_raw=n("selector_raw_turn_ids"), selected=n("selected_turn_ids"),
        floor_dropped=n("floor_dropped_turn_ids"),
        narrator_kept=n("narrator_kept_turn_ids"),
        narrator_dropped=n("narrator_dropped_turn_ids"),
        in_dose=len(d.get("referenced_turn_ids") or []),
        tokens=d.get("total_tokens"), narrated="narrator" in tr,
    ))
F = pd.DataFrame(rows)
funnel = F.groupby("label")[["cluster_turns","shortlist","selector_raw","selected",
                             "floor_dropped","narrator_kept","in_dose","tokens"]].mean().round(1)
print("MEAN TURNS SURVIVING EACH STAGE (the funnel)\\n")
display(funnel)
print("\\nrouting path:"); display(F.groupby(["label","routed_via"]).size().unstack(fill_value=0))
print(f"\\nnarrator ran on {F.narrated.mean():.0%} of draws")
""")

md("""
## §5 · Stage-attributed misses — the actual deliverable

For every probe with gold labels we ask one question per stage, in cascade order, and stop at
the first stage that lost the turn. `gold_turn_ids` come from each benchmark's own labels:
CORAL qrels, CoSQL `source_turn_index` on callbacks, LoCoMo evidence `dia_id`s.
""")

code("""
STAGES = ["cluster_turn_ids", "shortlist_turn_ids", "selector_raw_turn_ids",
          "selected_turn_ids", "narrator_kept_turn_ids"]
BLAME  = {"cluster_turn_ids": "routing", "shortlist_turn_ids": "shortlist",
          "selector_raw_turn_ids": "selector", "selected_turn_ids": "floor",
          "narrator_kept_turn_ids": "narrator"}

def attribute(draw, gold_ids):
    \"\"\"Return {gold_turn_id: stage that lost it, or 'hit'}. Stages missing from the
    trace are SKIPPED, never counted as a loss - an absent key means the stage did
    not run on this draw, which is not evidence that it dropped anything.\"\"\"
    tr = draw.get("cascade_trace") or {}
    final = set(draw.get("referenced_turn_ids") or [])
    verdict = {}
    for g in gold_ids:
        if g in final:
            verdict[g] = "hit"; continue
        blame = "dose"                      # survived every traced stage, absent at the end
        for key in STAGES:
            ids = tr.get(key)
            if not isinstance(ids, list):
                continue
            if g not in ids:
                blame = BLAME[key]; break
        verdict[g] = blame
    return verdict

def report(pairs, title):
    \"\"\"pairs: [(draw, gold_turn_ids)]\"\"\"
    if not pairs:
        print(f"{title}: no gold-labelled probes found in this run"); return None
    per_probe, tally = [], {}
    for d, gold in pairs:
        v = attribute(d, gold)
        hits = sum(1 for s in v.values() if s == "hit")
        per_probe.append(dict(query=(d["query"] or "")[:70], n_gold=len(gold),
                              recall=hits/max(1,len(gold)), **{k: s for k, s in list(v.items())[:1]}))
        for s in v.values(): tally[s] = tally.get(s, 0) + 1
    n = sum(tally.values())
    print(f"\\n=== {title} — {len(pairs)} probes, {n} gold turns ===")
    print(f"fractional recall: {np.mean([p['recall'] for p in per_probe]):.3f}")
    t = (pd.Series(tally).sort_values(ascending=False).rename("gold turns").to_frame())
    t["share"] = (t["gold turns"] / n).map(lambda x: f"{x:.1%}")
    display(t)
    return pd.DataFrame(per_probe)
""")

md("""
### §5.1 · CORAL — recall/MRR only, and why

CORAL's gold is a set of **passage ids**, not turn ids, and nothing in the benchmark says which
*turn* held the evidence. So CORAL gets no stage attribution — that column would be invented.
What it does get is the number that matters for it: retrieval quality of the query Syringe's
dose produces, against the `gold_rewrite` oracle on the same passages.
""")

code("""
def coral_scores():
    out = {}
    for p in [CORAL_G1, CORAL_G4]:
        f = p.name
        if not p.exists():
            print(f"  (missing {f})"); continue
        for row in json.loads(p.read_text()):
            out[(f.replace('.json',''), row["condition"])] = {
                "n_scored": row.get("n_scored"), "recall": row.get("recall"),
                "mrr": row.get("mrr")}
    if not out:
        return None
    t = pd.DataFrame(out).T.round(3)
    t.index.names = ["group", "condition"]
    display(t.sort_index())
    return t

coral_tbl = coral_scores()
""")

code("""
# CORAL's failure mode is a BAD QUERY, not a lost turn: show the draws behind the
# worst-ranked probes next to the gold rewrite Syringe should have approximated.
def coral_worst(k=6):
    p = CORAL_G4
    if not p.exists():
        print("  (missing coral_g4.json)"); return
    rows = json.loads(p.read_text())
    syr = next((r for r in rows if r["condition"] == "syringe"), None)
    au  = next((r for r in rows if r["condition"] == "gold_rewrite"), None)
    if not syr:
        print("  (no syringe condition in coral_g4.json)"); return
    gold_rank = {(d["sample_id"], d["query"]): d.get("rank") for d in (au or {}).get("details", [])}
    det = sorted(syr["details"], key=lambda d: (d.get("rank") is None, -(d.get("rank") or 0)),
                 reverse=True)
    by_q = {(d["query"] or "").strip(): d for d in D if "coral" in (d["label"] or "").lower()}
    shown = 0
    for d in det:
        if shown >= k: break
        shown += 1
        print("=" * 100)
        print(f"QUERY        {d['query']}")
        print(f"syringe rank {d.get('rank')}   gold_rewrite rank {gold_rank.get((d['sample_id'], d['query']))}")
        print(f"gold pids    {d.get('gold')}")
        print(f"top10        {d.get('top10')}")
        dr = by_q.get((d["query"] or "").strip())
        if dr:
            print(f"resolved     {dr.get('resolved_query')}")
            print(f"routed       {dr.get('routed_clusters')} via {dr.get('routed_via')}")
            print(textwrap.indent((dr.get("dose_text") or "")[:1200], "  "))
        else:
            print("  (no matching draw recorded for this query)")
        print()

coral_worst()
""")

md("### §5.2 · CoSQL callbacks (long + native)")
code("""
def cosql_pairs():
    pairs = []
    for p in [COSQL_LONG, COSQL_NATIVE]:
        f = p.name
        if not p.exists():
            print(f"  (missing {f})"); continue
        recs = [json.loads(l) for l in p.open() if l.strip()]
        by_q = {(d["query"] or "").strip(): d for d in D if "cosql" in (d["label"] or "").lower()}
        n_cb = matched = 0
        for r in recs:
            if r.get("condition") != "syringe":
                continue
            for cb in ((r.get("metrics") or {}).get("callbacks") or []):
                n_cb += 1
                q = (cb.get("query") or "").strip()
                src = cb.get("source_turn_index")
                # CoSQL turn ids are assigned 0-based in inject order, one per
                # record(), so source_turn_index IS the graph turn id -- no remap.
                if q in by_q and src is not None:
                    pairs.append((by_q[q], [src])); matched += 1
        print(f"  {f}: {n_cb} callbacks, {matched} joined to a recorded draw")
    return pairs

cosql_df = report(cosql_pairs(), "CoSQL callbacks")
""")

md("""
### §5.3 · LoCoMo

LoCoMo gold is a `dia_id` like `D3:13`, which is **only unique within a sample** — under
interleaving the same string appears once per sample in the run. The join therefore goes
through the session's own `dia_id -> turn_id` map, never through the string alone.
""")

code("""
def locomo_pairs():
    p = locomo_ckpt()
    if p is None or not p.exists():
        print("  (no locomo checkpoint found - run §2.3)"); return []
    recs = [json.loads(l) for l in p.open() if l.strip()]
    by_q = {(d["query"] or "").strip(): d for d in D
            if "locomo" in (d["label"] or "").lower() or "convmem" in (d["label"] or "").lower()}
    pairs, n_qa, no_gold = [], 0, 0
    for r in recs:
        if r.get("condition") != "syringe":
            continue
        for q_rec in ((r.get("metrics") or {}).get("per_qa") or []):
            n_qa += 1
            q = (q_rec.get("question") or "").strip()
            g = q_rec.get("gold_turn_ids")     # resolved per-session via the dia_id map
            if not g:
                no_gold += 1; continue
            if q in by_q:
                pairs.append((by_q[q], list(g)))
    print(f"  {n_qa} questions; {no_gold} with no ingestible gold (adversarial/truncated); "
          f"{len(pairs)} joined to a recorded draw")
    return pairs

locomo_df = report(locomo_pairs(), "LoCoMo")
""")

md("""
## §6 · Read the worst draws

The tables say which stage to fix; these say what to write in the prompt. For each dataset we
print the probes where recall was 0, with the routed clusters, what the selector saw, and the
dose that actually went to the agent.
""")

code("""
def worst(pairs, k=5):
    scored = []
    for d, gold in pairs:
        v = attribute(d, gold)
        r = sum(1 for s in v.values() if s == "hit") / max(1, len(gold))
        scored.append((r, d, gold, v))
    scored.sort(key=lambda x: x[0])
    for r, d, gold, v in scored[:k]:
        tr = d.get("cascade_trace") or {}
        print("=" * 100)
        print(f"QUERY      {d['query']}")
        print(f"RESOLVED   {d.get('resolved_query')}")
        print(f"recall     {r:.2f}   gold={gold}   blame={v}")
        print(f"routed     {d.get('routed_clusters')} via {d.get('routed_via')}")
        for key in STAGES:
            if key in tr: print(f"  {key:26s} {tr[key]}")
        print(f"  final dose turns          {d.get('referenced_turn_ids')}  ({d.get('total_tokens')} tok)")
        if tr.get("narrator_omitted"): print(f"  narrator omitted: {tr['narrator_omitted']}")
        print("-" * 100)
        print(textwrap.indent((d.get("dose_text") or "")[:1500], "  "))
        print()

for name, pf in [("CoSQL", cosql_pairs), ("LoCoMo", locomo_pairs)]:
    pr = pf()
    if pr:
        print(f"\\n\\n############ WORST {name} DRAWS ############\\n"); worst(pr, k=4)
""")

md("""
## §7 · Observe UI

```bash
.venv/bin/python -m syringe.observability.server --port 8848
```

then open <http://127.0.0.1:8848>. Every §2 run wrote to `.syringe/observability.db` with
`--observe`, so the sessions, per-turn snapshots, draws, and the new per-stage id sets in
`cascade_trace` are all there. Sort by recency to see this run's sessions at the top.
""")

nb = {"cells": C, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
      "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
out = "notebooks/aaai_evals/A7_reingest_gap_report.ipynb"
json.dump(nb, open(out, "w"), indent=1)
print("wrote", out, len(C), "cells")
