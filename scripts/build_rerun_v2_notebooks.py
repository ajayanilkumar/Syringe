"""Generate the four Syringe-only rerun notebooks (notebooks/rerun_v2/).

Notebooks are built from source here rather than hand-edited as JSON so the
four stay structurally identical: same setup contract, same resume story, same
state/spend cells. Edit this file and re-run it to regenerate.

    python scripts/build_rerun_v2_notebooks.py
"""
from __future__ import annotations

import json
import os

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "notebooks", "rerun_v2")

# ---------------------------------------------------------------- helpers ---
def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": text.strip().splitlines(True)}


SETUP = '''
# Point THIS kernel at the rerun's own db + results before importing syringe.
import sys, os, json
from pathlib import Path
sys.path.insert(0, str(Path.cwd() if (Path.cwd() / "_scope.py").exists()
                       else Path.cwd() / "notebooks" / "rerun_v2"))
import _scope as S

INFO = S.activate("{bench}")
S.banner(INFO)
'''

STATE = '''
# Safe to run ANY TIME — including from a second kernel while a run is in flight.
print(json.dumps(S.spend(), indent=2))
print()
st = S.db_stats()
print(f"observability db : {{st['db']}}")
print(f"  sessions       : {{st['sessions']}}")
print(f"  turns          : {{st['turns']}}")
for label, n in (st.get("by_label") or []):
    print(f"    {{n:>5}}  {{label}}")
'''

RESUME_MD = '''
## Pause & resume contract

**Interrupt any run cell whenever you like.** The kernel-stop is forwarded to the
driver, which flushes its checkpoint and exits; re-running the same cell picks up
from the last completed unit. Nothing already paid for is ever re-paid.

{granularity}

Spend is metered from the API's own `usage` into `runs/{tag}/results/spend/{bench}.json`
and **hard-capped at ${cap:.2f}** — the run aborts at a checkpointed boundary if it
trips, so raising the cap and re-running resumes cleanly.
'''

ISOLATION_MD = '''
Everything here writes to a **brand-new namespace** (`runs/{tag}/`) — a fresh
`observability.db` and fresh result files. The existing `.syringe/observability.db`
and `results/` from previous campaigns are never read or written.

**Syringe only.** No baselines are run; published baseline numbers are reused.
'''


def build(bench, title, blurb, granularity, run_cells, results_cell, export_cell,
          preflight_cell, cap):
    # Read from _scope so the notebook prose can never disagree with where the
    # run actually writes -- a stale "runs/v2/" in the text would send you
    # looking for results in the wrong namespace.
    import importlib.util as _u, os as _os
    _sp = _u.spec_from_file_location(
        "_scope", _os.path.join(OUT_DIR, "_scope.py"))
    _sc = _u.module_from_spec(_sp); _sp.loader.exec_module(_sc)
    tag = _sc.RUN_TAG
    cells = [
        md(f"# {title}\n\n{blurb}\n" + ISOLATION_MD.format(tag=tag)),
        md(RESUME_MD.format(granularity=granularity, tag=tag, bench=bench, cap=cap)),
        md("## §0 · Setup"),
        code(SETUP.format(bench=bench)),
        md("## §1 · Preflight — verify inputs and show what is already done"),
        code(preflight_cell),
        md("## §2 · Run"),
    ]
    for hdr, src in run_cells:
        if hdr:
            cells.append(md(hdr))
        cells.append(code(src))
    cells += [
        md("## §3 · State — spend and capture (safe any time, even mid-run)"),
        code(STATE),
        md("## §4 · Results"),
        code(results_cell),
        md("## §5 · Export for the paper"),
        code(export_cell),
    ]
    nb = {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python",
                       "name": "python3"},
        "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 5}
    path = os.path.join(OUT_DIR, f"{title.split(' ·')[0]}_{bench}_syringe.ipynb")
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(path, "w") as f:
        json.dump(nb, f, indent=1)
    print("wrote", path)


# ================================================================== tau2 ====
build(
    bench="tau2",
    title="R1 · tau2 telecom — Syringe only",
    blurb="All **114 telecom tasks** under `syringe_agent`.",
    granularity=(
        "* **Per task** — tau2's own checkpoint (`auto_resume`) skips any "
        "`(trial, task_id, seed)` already completed under this run's `--run-tag`.\n"
        "* The tag is what makes this a *new* run: without it `auto_resume` would "
        "inherit the previous campaign's finished tasks and silently under-run."),
    cap=30.0,
    preflight_cell='''
# tau2 lives in .venv-tau2, NOT this kernel's venv — query it out-of-process.
import subprocess
sc = S.SCOPE["tau2"]
r = subprocess.run(
    [INFO["python"], "-c",
     "from tau2.registry import registry;"
     f"print('NTASKS', len(registry.get_tasks_loader('{sc['domain']}')()))"],
    cwd=S.REPO, env=os.environ, capture_output=True, text=True)
# tau2 logs to stdout/stderr on import, so pick the tagged line out rather
# than trusting the whole stream.
avail = next((l.split()[1] for l in r.stdout.splitlines() if l.startswith("NTASKS")),
             f"?? ({(r.stderr or r.stdout).strip()[-120:]})")
print(f"tau2 {sc['domain']}: {avail} tasks available, scope wants {sc['tasks']}")

OUT = S.out_path("tau2", "telecom.json")
print(f"out: {OUT}")
if OUT.exists():
    d = json.load(open(OUT))
    sims = d.get("simulations", [])
    print(f"  RESUME: {len(sims)} simulations already recorded")
else:
    print("  fresh run (no results file yet)")
print(f"\\ntau2's own resume checkpoint namespace: syringe_tau2_"
      f"{sc['conditions']}_{sc['domain']}_{S.RUN_TAG}")
''',
    run_cells=[(None, '''
sc = S.SCOPE["tau2"]
S.run([INFO["python"], "scripts/run_tau2.py",
       "--domain", sc["domain"],
       "--tasks", sc["tasks"],
       "--conditions", sc["conditions"],
       "--agent-model", S.AGENT_MODEL,
       "--user-model", S.AGENT_MODEL,
       "--run-tag", f"_{S.RUN_TAG}",
       "--out", S.out_path("tau2", "telecom.json"),
       "--observe"])
''')],
    results_cell='''
OUT = S.out_path("tau2", "telecom.json")
if not OUT.exists():
    print("no results yet — run §2")
else:
    d = json.load(open(OUT))
    sims = [s for s in d.get("simulations", []) if s.get("reward_info")]
    def strict(ri):
        # Read from the saved JSON, so reward_info is a dict here — but keep the
        # attribute path too, matching run_tau2.py, so this cell cannot diverge
        # from how the run itself scored (that mismatch already caused one crash).
        rb = (ri.get("reward_breakdown") if isinstance(ri, dict)
              else getattr(ri, "reward_breakdown", None)) or {}
        if hasattr(rb, "model_dump"): rb = rb.model_dump()
        if not rb: return 0.0
        p = 1.0
        for v in rb.values():
            if isinstance(v, (int, float)): p *= v
        return p
    r = [strict(s["reward_info"]) for s in sims]
    n = len(r)
    print(f"n            = {n} / {S.SCOPE['tau2']['tasks']}")
    if n:
        print(f"pass@1       = {sum(1 for x in r if x >= 1.0)/n:.3f}")
        print(f"avg_reward   = {sum(r)/n:.3f}")
        print("\\nNOTE: strict reward = product of reward_breakdown components "
              "(escalation-to-human is NOT counted as success).")
''',
    export_cell='''
OUT = S.out_path("tau2", "telecom.json")
if OUT.exists():
    d = json.load(open(OUT))
    sims = [s for s in d.get("simulations", []) if s.get("reward_info")]
    def strict(ri):
        # Read from the saved JSON, so reward_info is a dict here — but keep the
        # attribute path too, matching run_tau2.py, so this cell cannot diverge
        # from how the run itself scored (that mismatch already caused one crash).
        rb = (ri.get("reward_breakdown") if isinstance(ri, dict)
              else getattr(ri, "reward_breakdown", None)) or {}
        if hasattr(rb, "model_dump"): rb = rb.model_dump()
        if not rb: return 0.0
        p = 1.0
        for v in rb.values():
            if isinstance(v, (int, float)): p *= v
        return p
    r = [strict(s["reward_info"]) for s in sims]
    n = max(1, len(r))
    summary = {"benchmark": "tau2", "condition": "syringe_agent",
               "domain": S.SCOPE["tau2"]["domain"], "run_tag": S.RUN_TAG,
               "n": len(r), "pass@1": sum(1 for x in r if x >= 1.0)/n,
               "avg_reward": sum(r)/n, "models": {"agent": S.AGENT_MODEL},
               "spend": S.spend("tau2")["tau2"], "source": str(OUT)}
    p = S.out_path("tau2", "SUMMARY.json")
    json.dump(summary, open(p, "w"), indent=2)
    print("wrote", p); print(json.dumps(summary, indent=2))
''')

# ================================================================= cosql ====
build(
    bench="cosql",
    title="R2 · CoSQL — Syringe only",
    blurb="Both regimes: **native** (as-published dialogues) and **long** "
          "(CoSQL-Long: 8 dialogues/session with callbacks — the interference test).",
    granularity=(
        "* **Per dialogue** — one fsync'd `JSONLCheckpoint` line per completed "
        "dialogue, so an interrupt costs at most the dialogue in flight.\n"
        "* native and long write to **separate** checkpoint files and resume "
        "independently."),
    cap=16.0,
    preflight_cell='''
for mode in S.SCOPE["cosql"]["modes"]:
    p = S.out_path("cosql", f"{mode}.jsonl")
    prog = S.ckpt_progress(p)
    print(f"{mode:>7}: {prog['done']}/{S.SCOPE['cosql']['tasks'][mode]} dialogues done -> {p}")
print()
print("dataset:", os.getenv("COSQL_DIR", "data/cosql_dataset"),
      "|", "OK" if Path("data/cosql_dataset").exists() else "MISSING")
''',
    run_cells=[
        ("""### native — 292 dialogues

Short-session control (median 3.4 turns). The published field is a narrow
0.506-0.579 band, so this arm discriminates weakly — it is the baseline against
which `long` shows interference.

Set `RUN_NATIVE = False` to skip.""", '''
RUN_NATIVE = True

sc = S.SCOPE["cosql"]
if RUN_NATIVE:
    S.run([S.PY, "scripts/run_cosql.py",
           "--mode", "native", "--tasks", sc["tasks"]["native"],
           "--conditions", sc["conditions"],
           "--provider", S.PROVIDER, "--model", S.WORK_MODEL,
           "--out", S.out_path("cosql", "native.jsonl"),
           "--observe"])
'''),
        ("""### long (CoSQL-Long) — 26 sessions

The interference condition (~32 turns/session) and the one place Syringe
already leads the published field (0.506 vs full_history 0.469).

Measured estimate **$3-6, ~2.4 h**. Set `RUN_LONG = False` to skip.""", '''
RUN_LONG = True

sc = S.SCOPE["cosql"]
if RUN_LONG:
    S.run([S.PY, "scripts/run_cosql.py",
           "--mode", "long", "--tasks", sc["tasks"]["long"],
           "--conditions", sc["conditions"],
           "--provider", S.PROVIDER, "--model", S.WORK_MODEL,
           "--out", S.out_path("cosql", "long.jsonl"),
           "--observe"])
'''),
    ],
    results_cell='''
import statistics
for mode in S.SCOPE["cosql"]["modes"]:
    p = S.out_path("cosql", f"{mode}.jsonl")
    if not p.exists():
        print(f"{mode:>7}: not started"); continue
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    rw = [r["metrics"].get("reward", 0.0) for r in rows if not r.get("error")]
    tk = [r["metrics"].get("avg_prompt_tokens") for r in rows
          if r["metrics"].get("avg_prompt_tokens")]
    print(f"{mode:>7}: exec_acc={statistics.mean(rw):.3f}  "
          f"tokens/turn={statistics.mean(tk):.0f}  n={len(rw)}  "
          f"errors={sum(1 for r in rows if r.get('error'))}"
          if rw else f"{mode:>7}: no scored rows yet")
''',
    export_cell='''
import statistics
out = {"benchmark": "cosql", "condition": "syringe", "run_tag": S.RUN_TAG,
       "model": S.WORK_MODEL, "modes": {}, "spend": S.spend("cosql")["cosql"]}
for mode in S.SCOPE["cosql"]["modes"]:
    p = S.out_path("cosql", f"{mode}.jsonl")
    if not p.exists(): continue
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    rw = [r["metrics"].get("reward", 0.0) for r in rows if not r.get("error")]
    if rw:
        out["modes"][mode] = {"exec_acc": statistics.mean(rw), "n": len(rw),
                              "source": str(p)}
p = S.out_path("cosql", "SUMMARY.json")
json.dump(out, open(p, "w"), indent=2)
print("wrote", p); print(json.dumps(out, indent=2))
''')

# ================================================================ locomo ====
build(
    bench="locomo",
    title="R3 · LoCoMo — Syringe only",
    blurb="Interleaved accumulation at **N=1, 3, 6** — the interference curve.",
    granularity=(
        "* **Per QA** within a block (`<ckpt>.qa.jsonl`) — a stop at QA 150/199 "
        "resumes at 151.\n"
        "* **Per `--ingest-every` turns during ingest** (`<ckpt>.ingest/`) — ingest "
        "is the expensive half (a ~6-call cascade per turn), and it is now "
        "snapshotted mid-block, so pausing *during ingest* no longer discards it.\n"
        "* **Per (condition, N) block** in the main checkpoint.\n\n"
        "The ingest snapshot is fingerprinted against the exact turn sequence: change "
        "`--n-grid`/`--max-turns` and it re-ingests from scratch rather than resuming "
        "onto a mismatched index."),
    cap=20.0,
    preflight_cell='''
from syringe.eval.run_id import latest_run_id
data = Path("data/convmem/locomo10.json")
print("dataset:", data, "|", "OK" if data.exists() else "MISSING")

sc = S.SCOPE["locomo"]
print(f"scope: N={sc['n_grid']}  max_qa={sc['max_qa']}  "
      f"max_turns={sc['max_turns']}  ingest_every={sc['ingest_every']}")

rid = latest_run_id("convmem", "locomo", "interleave")
print(f"\\nresume run_id: {rid or '(none — first run will create one)'}")
for f in sorted((S.RESULTS_DIR / "convmem").glob("*")) if (S.RESULTS_DIR / "convmem").exists() else []:
    print(f"  {f.name}")
''',
    run_cells=[(None, '''
sc = S.SCOPE["locomo"]

# Which accumulation points to run THIS time. Blocks are independent and each
# gets its own checkpoint record (interleave_N1 / _N3 / _N6), so running a
# subset now and the rest later costs nothing extra -- the completed blocks are
# skipped on the next run.
#
# Cost/time is dominated by the largest N (the cluster block is re-read on every
# ingested turn AND every draw, and N=6 holds ~40 clusters):
#     N=1   419 turns + 199 QA  ~= $3   ~1.2 h
#     N=3  1288 turns + 199 QA  ~= $15  ~3.5 h
#     N=6  2788 turns + 199 QA  ~= $56  ~7.5 h   <- exceeds the $30 cap alone
N_GRID = [1]                      # <- [1, 3, 6] for the full curve

S.run([S.PY, "scripts/run_convmem_local.py",
       "--dataset", "locomo", "--mode", "interleave",
       "--n-grid", *[str(n) for n in N_GRID],
       "--max-qa", sc["max_qa"], "--max-turns", sc["max_turns"],
       "--conditions", sc["conditions"],
       "--ingest-every", sc["ingest_every"],
       "--provider", S.PROVIDER,
       "--observe"])
''')],
    results_cell='''
ck_dir = S.RESULTS_DIR / "convmem"
files = sorted(ck_dir.glob("*locomo*.jsonl")) if ck_dir.exists() else []
files = [f for f in files if not f.name.endswith(".qa.jsonl")]
if not files:
    print("no checkpoint yet — run §2")
else:
    p = files[-1]
    print("checkpoint:", p.name, "\\n")
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    print(f"{'N':>4} {'f1':>7} {'judge':>7} {'recall@k':>9} {'qa':>4} {'turns':>6} {'toks':>7}")
    for r in sorted(rows, key=lambda r: r["task_id"]):
        m = r["metrics"]
        f = lambda x: f"{x:.3f}" if isinstance(x, (int, float)) else "  —  "
        print(f"{m.get('n_accumulated','?'):>4} {f(m.get('f1')):>7} "
              f"{f(m.get('reward')):>7} {f(m.get('recall_at_k')):>9} "
              f"{m.get('n_qa','?'):>4} {m.get('n_turns','?'):>6} "
              f"{m.get('avg_prompt_tokens',0):>7.0f}"
              + (f"   ERR {r['error'][:40]}" if r.get("error") else ""))
    print("\\nrecall@k IS captured here (Axis 2) — it is computed per QA and "
          "averaged per block, even though the paper's LoCoMo table currently "
          "reports only judge/f1.")
''',
    export_cell='''
ck_dir = S.RESULTS_DIR / "convmem"
files = [f for f in sorted(ck_dir.glob("*locomo*.jsonl"))
         if not f.name.endswith(".qa.jsonl")] if ck_dir.exists() else []
if files:
    p = files[-1]
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    out = {"benchmark": "locomo", "condition": "syringe", "mode": "interleave",
           "run_tag": S.RUN_TAG, "provider": S.PROVIDER,
           "points": [{"N": r["metrics"].get("n_accumulated"),
                       "f1": r["metrics"].get("f1"),
                       "judge": r["metrics"].get("reward"),
                       "recall_at_k": r["metrics"].get("recall_at_k"),
                       "n_qa": r["metrics"].get("n_qa"),
                       "avg_prompt_tokens": r["metrics"].get("avg_prompt_tokens"),
                       "by_category_f1": r["metrics"].get("by_category_f1"),
                       "by_category_recall": r["metrics"].get("by_category_recall"),
                       "error": r.get("error")}
                      for r in sorted(rows, key=lambda r: r["task_id"])],
           "spend": S.spend("locomo")["locomo"], "source": str(p)}
    q = S.out_path("locomo", "SUMMARY.json")
    json.dump(out, open(q, "w"), indent=2)
    print("wrote", q); print(json.dumps(out["points"], indent=2))
''')

# ================================================================= coral ====
build(
    bench="coral",
    title="R4 · CORAL — Syringe only",
    blurb="Both regimes: **G1** (native, group-size 1) and **G4** (interleaved "
          "interference, group-size 4).",
    granularity=(
        "* **Per session** — a sidecar progress file per condition checkpoints "
        "after each fully-scored session, so an interrupt resumes at the next "
        "session rather than restarting the sweep.\n"
        "* **Per condition** in `--out` with `--resume`.\n\n"
        "Session granularity is deliberate: memory resets at each session boundary, "
        "so that is the only point where resumed state is provably clean."),
    cap=10.0,
    preflight_cell='''
d = Path("data/coral")
print("dataset:", d, "|", "OK" if d.exists() else "MISSING")
print("bm25 cache:", "built" if (d / "bm25_index.pkl").exists()
      else "will be built on first run (slow, one-off, free)")
print()
for g in S.SCOPE["coral"]["groups"]:
    out = S.out_path("coral", f"{g}.json")
    prog = list(S.out_path("coral").parent.glob(f"coral/{g}.*.progress.json"))
    print(f"{g}: out={'exists' if out.exists() else 'fresh'}  "
          f"sidecars={[p.name for p in prog] or 'none'}")
''',
    run_cells=[
        ("""### G1 — native (group-size 1)

200 sessions, 651 turns, 381 scored draws. Short sessions (3.3 turns each), so
this is the control arm rather than the interference test.

Measured estimate **$2.90-3.30, ~2 h**. Set `RUN_G1 = False` to skip.""", '''
RUN_G1 = True

sc = S.SCOPE["coral"]
if RUN_G1:
    S.run([S.PY, "scripts/run_coral.py",
           "--data-dir", "data/coral",
           "--sessions", sc["sessions"]["G1"], "--group-size", sc["groups"]["G1"],
           "--conditions", sc["conditions"], "--provider", S.PROVIDER,
           "--out", S.out_path("coral", "G1.json"),
           "--resume", "--observe"])
'''),
        ("""### G4 — interference (group-size 4)

The real interference test, and the most expensive run in the campaign:
6,480 turns / 3,778 scored draws => **$24-48, ~19 h**.

Set `RUN_G4 = False` to skip and do G1 alone first.""", '''
RUN_G4 = True

sc = S.SCOPE["coral"]
if RUN_G4:
    S.run([S.PY, "scripts/run_coral.py",
           "--data-dir", "data/coral",
           "--sessions", sc["sessions"]["G4"], "--group-size", sc["groups"]["G4"],
           "--conditions", sc["conditions"], "--provider", S.PROVIDER,
           "--out", S.out_path("coral", "G4.json"),
           "--resume", "--observe"])
'''),
    ],
    results_cell='''
for g in S.SCOPE["coral"]["groups"]:
    p = S.out_path("coral", f"{g}.json")
    if not p.exists():
        print(f"{g}: not started"); continue
    for cond in json.load(open(p)):
        rec = cond.get("recall", {})
        rs = "  ".join(f"r@{k}={v:.3f}" for k, v in sorted(rec.items(), key=lambda x: int(x[0])))
        print(f"{g} {cond['condition']:>10}: {rs}  mrr={cond.get('mrr',0):.3f}  "
              f"n={cond.get('n_scored',0)}")
print("\\nRecall is FRACTIONAL — |gold n top_k| / |gold| — matching every published "
      "CORAL condition. Do not compare against a binary hit@k.")
print("Recompute from details rather than trusting a stored aggregate "
      "(CORAL_G4's published syringe aggregate was corrupt).")
''',
    export_cell='''
out = {"benchmark": "coral", "condition": "syringe", "run_tag": S.RUN_TAG,
       "groups": {}, "spend": S.spend("coral")["coral"]}
for g in S.SCOPE["coral"]["groups"]:
    p = S.out_path("coral", f"{g}.json")
    if not p.exists(): continue
    for cond in json.load(open(p)):
        if cond["condition"] != "syringe": continue
        det = cond.get("details", [])
        # Recompute from details — never trust the stored aggregate.
        ks = (5, 10, 20)
        hits = {k: 0.0 for k in ks}; rr = 0.0; n = 0
        for dd in det:
            gold = set(dd.get("gold") or [])
            if not gold: continue
            n += 1
            top = dd.get("top10") or []
            for k in ks:
                hits[k] += len(gold & set(top[:k])) / len(gold)
            rank = dd.get("rank")
            rr += (1.0 / rank) if rank else 0.0
        out["groups"][g] = {
            "n_scored": n,
            "recall_recomputed": {str(k): hits[k] / max(1, n) for k in ks},
            "mrr_recomputed": rr / max(1, n),
            "recall_stored": cond.get("recall"), "mrr_stored": cond.get("mrr"),
            "source": str(p)}
q = S.out_path("coral", "SUMMARY.json")
json.dump(out, open(q, "w"), indent=2)
print("wrote", q); print(json.dumps(out["groups"], indent=2))
''')

print("\\nAll four notebooks written to", OUT_DIR)
