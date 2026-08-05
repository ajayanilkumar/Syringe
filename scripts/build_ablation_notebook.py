"""Generate the component-ablation notebook (notebooks/rerun_v2/A1_ablation.ipynb).

Built from source, like the R1-R4 notebooks, so the ablation arms cannot drift
from the config flags they actually flip.

    python scripts/build_ablation_notebook.py
"""
from __future__ import annotations

import json
import os

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "notebooks", "rerun_v2")


def md(t):
    return {"cell_type": "markdown", "metadata": {},
            "source": t.strip().splitlines(True)}


def code(t):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": t.strip().splitlines(True)}


CELLS = []
A = CELLS.append

A(md(r"""
# A1 · Component ablations

Five arms, each disabling ONE component with everything else held fixed, plus
the full system as the control. Fills Table `tab:ablation`.

| arm | flag flipped | what it removes |
|---|---|---|
| Syringe (full) | — | control |
| w/o cluster router | `use_clustering=False` | routing collapses to flat search over all turns |
| w/o ArtifactNode tier | `use_artifacts=False` | raw tool outputs dropped; only resolved paraphrases remain |
| w/o turn selector | `use_turn_selector=False` | scored ranking inside routed clusters → plain recency |
| w/o reference links | `use_reference_links=False`, `reference_expand=False` | cross-cluster edges severed; iteration-2 expansion cannot fire |
| w/o narrator | `use_narrator=False` | dose rendering skipped; selected turns emitted raw |

Every flag is a real switch read on the live code path. Arms are driven by the
`SYRINGE_ABLATION` env var (a JSON dict of config overrides applied by
`apply_env_ablation`), which **raises on an unknown field** — a typo fails the
arm loudly instead of silently running the full system.

## Scope: the ten best-performing units per dataset

Selecting on the FULL system's own successes makes this a measurement of what
each component was contributing *where it was already working*. An arm can only
lose ground, so a delta of zero is real evidence the component was inert on
those cases. A random or hardest-case sample would instead mix "this component
was load-bearing" with "this case was hopeless anyway".

**Read the unit definitions before quoting the table** — they differ per dataset
because that is the finest granularity each harness records:

| dataset | unit | "best ten" means | metric |
|---|---|---|---|
| LoCoMo | QA pair | highest `f1` | f1 |
| CORAL | retrieval draw | gold ranked highest (`rank` closest to 1) | MRR |
| CoSQL | **dialogue** | highest exec accuracy | accuracy |
| tau2 | **task** (a full simulation) | passed strict, fewest messages | pass@1 |

CoSQL and tau2 record no per-turn score — only per-dialogue and per-task — so
"ten turns" is not selectable there and the unit is a whole dialogue / task.
Say so in the paper caption rather than implying a uniform turn-level holdout.

One consequence worth knowing for CORAL: `run_coral.py` filters by *session*,
not by draw, and sessions carry 1–4 draws each. The arm therefore runs whole
sessions and the table is scored on the ten pinned draws only.
"""))

A(md("## §0 · Setup"))
A(code('''
import sys, os, json, glob, subprocess
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path.cwd() if (Path.cwd() / "_scope.py").exists()
                       else Path.cwd() / "notebooks" / "rerun_v2"))
import _scope as S

INFO = S.activate("ablation")          # SYRINGE_HOME + SYRINGE_RESULTS_DIR
ABL = S.RESULTS_DIR / "ablation"
ABL.mkdir(parents=True, exist_ok=True)
print(f"run tag : {S.RUN_TAG}")
print(f"output  : {ABL}")
print(f"db      : {S.OBS_DB}")

ARMS = {
    "full":               {},
    "no_cluster_router":  {"use_clustering": False},
    "no_artifact_tier":   {"use_artifacts": False},
    "no_turn_selector":   {"use_turn_selector": False},
    "no_reference_links": {"use_reference_links": False, "reference_expand": False},
    "no_narrator":        {"use_narrator": False},
}
LABEL = {"full": "Syringe (full)", "no_cluster_router": "w/o cluster router",
         "no_artifact_tier": "w/o ArtifactNode tier",
         "no_turn_selector": "w/o turn selector",
         "no_reference_links": "w/o reference links", "no_narrator": "w/o narrator"}

for k, v in ARMS.items():
    print(f"  {k:<20} {v or '(control)'}")
'''))

A(md("""### Sanity check — every flag is a real config field

`apply_env_ablation` raises on an unknown key. Running it here means a renamed
field, or an arm whose "off" value is already the default (a silent no-op arm),
fails now in a free local call rather than three dollars into a sweep.
"""))
A(code('''
from syringe.core.config import SyringeConfig, apply_env_ablation

base = SyringeConfig()
for arm, ov in ARMS.items():
    if not ov:
        continue
    os.environ["SYRINGE_ABLATION"] = json.dumps(ov)
    cfg = apply_env_ablation(SyringeConfig())
    for k, want in ov.items():
        got, before = getattr(cfg, k), getattr(base, k)
        assert got == want, f"{arm}: {k} did not apply"
        assert before != want, f"{arm}: {k} default is ALREADY {want} — arm is a no-op!"
        print(f"  {arm:<20} {k:<22} {before} -> {got}")
os.environ.pop("SYRINGE_ABLATION", None)
print("\\nall arms flip a real field away from its default")
'''))

A(md("""## §1 · Pin the ten units per dataset

Read from the completed full-system runs and write `selection.json`. That file
is the contract: every arm is scored on exactly these units, and the run cells
below refuse to start without it.
"""))

A(code('''
sel = {}

def _newest(pattern):
    g = [x for x in glob.glob(pattern) if not x.endswith((".qa.jsonl", ".ingest"))]
    return max(g, key=os.path.getmtime) if g else None

# ---- LoCoMo: top-10 QA by f1 -----------------------------------------------
f = _newest(str(S.RESULTS_DIR / "convmem" / "*locomo*qa*.jsonl"))
if f:
    per = json.loads(open(f).readline())["metrics"]["per_qa"]
    # qid is null in these records; the question text is the stable identity.
    top = sorted(per, key=lambda q: (-(q.get("f1") or 0), q["question"]))[:10]
    sel["locomo"] = {"unit": "qa", "source": os.path.basename(f),
                     "ids": [q["question"] for q in top],
                     "full_score": mean(q.get("f1") or 0 for q in top)}
    print(f"locomo: 10/{len(per)} QA · full-system mean f1 = "
          f"{sel['locomo']['full_score']:.3f}  [{os.path.basename(f)}]")
else:
    print("locomo: no completed run — run R3 N=1 first")

# ---- CORAL: top-10 draws by rank (sessions are what actually get run) -------
p = S.RESULTS_DIR / "coral" / "G1.json"
if p.exists():
    syr = next(c for c in json.load(open(p)) if c["condition"] == "syringe")
    hits = [d for d in syr["details"] if d.get("rank")]
    top = sorted(hits, key=lambda d: (d["rank"], d["sample_id"]))[:10]
    sess = sorted({d["session"] for d in top})
    sel["coral"] = {"unit": "draw", "ids": [d["sample_id"] for d in top],
                    "sessions": sess,
                    "full_score": mean(1.0 / d["rank"] for d in top)}
    print(f"coral : 10/{len(hits)} draws across {len(sess)} sessions · "
          f"full-system MRR = {sel['coral']['full_score']:.3f}")
else:
    print("coral : no completed run — run R4 G1 first")

# ---- CoSQL: top-10 DIALOGUES by accuracy (no per-turn score exists) ---------
p = S.RESULTS_DIR / "cosql" / "long.jsonl"
if p.exists():
    rows = [json.loads(l) for l in open(p) if l.strip()]
    ok = [r for r in rows if not r.get("error") and r.get("condition") == "syringe"]
    top = sorted(ok, key=lambda r: (-(r["metrics"].get("accuracy") or 0),
                                    r["task_id"]))[:10]
    sel["cosql"] = {"unit": "dialogue", "ids": [r["task_id"] for r in top],
                    "full_score": mean(r["metrics"].get("accuracy") or 0 for r in top)}
    print(f"cosql : 10/{len(ok)} dialogues · full-system mean acc = "
          f"{sel['cosql']['full_score']:.3f}")
else:
    print("cosql : no completed run — run R2 long first")

# ---- tau2: 10 strict passes, fewest messages --------------------------------
def strict(ri):
    """Product of reward_breakdown — tau2's own top-level `reward` is lenient."""
    rb = (ri.get("reward_breakdown") if isinstance(ri, dict)
          else getattr(ri, "reward_breakdown", None)) or {}
    if hasattr(rb, "model_dump"):
        rb = rb.model_dump()
    if not rb:
        return 0.0
    v = 1.0
    for x in rb.values():
        if isinstance(x, (int, float)):
            v *= x
    return v

p = S.RESULTS_DIR / "tau2" / "telecom.json"
if p.exists():
    sims = [s for s in json.load(open(p))["simulations"] if s.get("reward_info")]
    passed = [s for s in sims if strict(s["reward_info"]) >= 1.0]
    top = sorted(passed, key=lambda s: (len(s.get("messages") or []), s["task_id"]))[:10]
    sel["tau2"] = {"unit": "task", "ids": [s["task_id"] for s in top],
                   "full_score": 1.0}
    print(f"tau2  : {len(top)} tasks from {len(passed)} strict passes "
          f"(of {len(sims)} run)")
    if len(top) < 10:
        print("        WARNING: fewer than 10 strict passes available — the tau2 "
              "column is on n<10 and the caption must say so")
else:
    print("tau2  : no completed run — run R1 first")

json.dump(sel, open(ABL / "selection.json", "w"), indent=1)
print(f"\\nwrote {ABL / 'selection.json'} — this pins the units for every arm")
'''))

A(md("""## §2 · Run the arms

Each arm re-runs the SAME pinned units with one flag flipped. Arms are
independent and individually resumable: each writes its own output file and the
cell skips anything already on disk, so an interrupt costs at most one arm.

Set `ARMS_TO_RUN` to a subset to go one at a time. Each dataset has its own cell
so you can inspect between them.

**Cost.** Ten units per dataset per arm is small — roughly $0.30–0.60 per cell,
so all 6 arms across LoCoMo+CORAL+CoSQL land in single-digit dollars.
`no_narrator` is cheapest (one fewer LLM call per draw); `no_cluster_router` is
dearest (flat search widens the candidate set). tau2 is by far the slowest — a
unit there is a whole multi-turn simulation — so it is opt-in.
"""))

A(code('''
ARMS_TO_RUN = list(ARMS)       # e.g. ["full", "no_narrator"] for a subset
RUN_TAU2 = False               # opt-in: slowest arm, needs .venv-tau2

sel = json.load(open(ABL / "selection.json"))

def arm_env(name, bench):
    """Env for one arm: the ablation JSON, its own spend tally, its own ckpt dir."""
    e = dict(os.environ)
    ov = ARMS[name]
    if ov:
        e["SYRINGE_ABLATION"] = json.dumps(ov)
    else:
        e.pop("SYRINGE_ABLATION", None)
    e["SYRINGE_SPEND_FILE"] = str(ABL / f"spend_{name}.json")
    # Isolate each arm's checkpoints so one arm never resumes another's records.
    d = ABL / "_work" / f"{bench}_{name}"
    d.mkdir(parents=True, exist_ok=True)
    e["SYRINGE_RESULTS_DIR"] = str(d)
    return e

def stream(cmd, env):
    print("$", " ".join(str(c) for c in cmd), flush=True)
    p = subprocess.Popen([str(c) for c in cmd], cwd=str(S.REPO), env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    print(f"[exit {rc}]", flush=True)
    return rc

print("arms:", ARMS_TO_RUN)
print("pinned:", {k: f"{len(v['ids'])} {v['unit']}s" for k, v in sel.items()})
'''))

A(md("""### LoCoMo — the 10 pinned QA

`run_convmem_local.py` has no id-filter flag, so the probe set is pinned by
`SYRINGE_QA_IDS`: a JSON file of question strings read in `accumulate.py`. It
replaces the stratified `--max-qa` cap outright and **raises** if any pinned
question is absent from the probe set, so an arm can never silently score a
different set of questions.
"""))
A(code('''
if "locomo" not in sel:
    print("no locomo selection — run §1 after R3 N=1 completes")
else:
    sc = S.SCOPE["locomo"]
    qa_file = ABL / "locomo_questions.json"
    json.dump(sel["locomo"]["ids"], open(qa_file, "w"), indent=1)

    for arm in ARMS_TO_RUN:
        done = [x for x in glob.glob(str(ABL / "_work" / f"locomo_{arm}" /
                                         "convmem" / "*.jsonl"))
                if not x.endswith((".qa.jsonl", ".ingest"))]
        if done:
            print(f"  {arm:<20} already done -> {os.path.basename(done[0])}")
            continue
        print(f"\\n=== locomo · {arm} ===", flush=True)
        env = arm_env(arm, "locomo")
        env["SYRINGE_QA_IDS"] = str(qa_file)
        stream([S.PY, "scripts/run_convmem_local.py",
                "--dataset", "locomo", "--mode", "interleave",
                "--n-grid", "1",
                "--max-qa", "199",              # SYRINGE_QA_IDS overrides this
                "--max-turns", sc["max_turns"],
                "--conditions", "syringe",
                "--ingest-every", sc["ingest_every"],
                "--provider", S.PROVIDER, "--observe"], env)
'''))

A(md("""### CORAL — the sessions holding the 10 pinned draws

`--session-ids-file` is a session filter, so this runs whole sessions (1–4 draws
each). Scoring in §4 keeps only the ten pinned `sample_id`s.
"""))
A(code('''
if "coral" not in sel:
    print("no coral selection — run §1 after R4 G1 completes")
else:
    sf = ABL / "coral_sessions.json"
    json.dump(sel["coral"]["sessions"], open(sf, "w"), indent=1)
    print(f"{len(sel['coral']['sessions'])} sessions -> "
          f"{len(sel['coral']['ids'])} scored draws")

    for arm in ARMS_TO_RUN:
        out = ABL / f"coral_{arm}.json"
        if out.exists():
            print(f"  {arm:<20} already done -> {out.name}")
            continue
        print(f"\\n=== coral · {arm} ===", flush=True)
        stream([S.PY, "scripts/run_coral.py", "--data-dir", "data/coral",
                "--group-size", "1", "--session-ids-file", sf,
                "--conditions", "syringe", "--provider", S.PROVIDER,
                "--out", out, "--resume", "--observe"], arm_env(arm, "coral"))
'''))

A(md("### CoSQL — the 10 pinned dialogues"))
A(code('''
if "cosql" not in sel:
    print("no cosql selection — run §1 after R2 long completes")
else:
    idf = ABL / "cosql_ids.json"
    json.dump(sel["cosql"]["ids"], open(idf, "w"), indent=1)

    for arm in ARMS_TO_RUN:
        out = ABL / f"cosql_{arm}.jsonl"
        if out.exists():
            print(f"  {arm:<20} already done -> {out.name}")
            continue
        print(f"\\n=== cosql · {arm} ===", flush=True)
        stream([S.PY, "scripts/run_cosql.py", "--mode", "long",
                "--conditions", "syringe",
                "--provider", S.PROVIDER, "--model", S.WORK_MODEL,
                "--task-ids-file", idf,
                "--out", out, "--observe"], arm_env(arm, "cosql"))
'''))

A(md("""### tau2 — the 10 pinned tasks  *(opt-in)*

Slowest by far: a unit is a full multi-turn simulation, and it runs in
`.venv-tau2`. `--run-tag` namespaces each arm's internal resume checkpoint so
arms cannot resume each other. Set `RUN_TAU2 = True` in §2 to enable.
"""))
A(code('''
if not RUN_TAU2:
    print("tau2 disabled (RUN_TAU2 = False in §2) — skipping")
elif "tau2" not in sel:
    print("no tau2 selection — run §1 after R1 completes")
else:
    idf = ABL / "tau2_ids.json"
    json.dump(sel["tau2"]["ids"], open(idf, "w"), indent=1)

    for arm in ARMS_TO_RUN:
        out = ABL / f"tau2_{arm}.json"
        if out.exists():
            print(f"  {arm:<20} already done -> {out.name}")
            continue
        print(f"\\n=== tau2 · {arm} ===", flush=True)
        stream([S.PY_TAU2, "scripts/run_tau2.py", "--domain", "telecom",
                "--task-ids-file", idf, "--conditions", "syringe_agent",
                "--agent-model", S.AGENT_MODEL, "--user-model", S.AGENT_MODEL,
                "--run-tag", f"abl_{arm}",
                "--out", out, "--observe"], arm_env(arm, "tau2"))
'''))

A(md("## §3 · Spend"))
A(code('''
tot = 0.0
print(f"  {'arm':<20} {'usd':>8}")
for arm in ARMS:
    f = ABL / f"spend_{arm}.json"
    u = json.load(open(f)).get("usd", 0.0) if f.exists() else 0.0
    tot += u
    print(f"  {arm:<20} {u:>8.3f}")
print(f"  {'TOTAL':<20} {tot:>8.3f}")
'''))

A(md("""## §4 · The ablation table

Each cell is that arm's score **on the pinned units only**. The delta block is
what the paper argues from: how much each component was contributing.

Metrics differ per dataset and are not comparable across columns —
CoSQL exec accuracy · tau2 strict pass@1 · CORAL MRR · LoCoMo f1.
"""))
A(code('''
def score(ds, arm):
    """Score one arm on one dataset over the pinned units. None if not run."""
    if ds == "locomo":
        g = [x for x in glob.glob(str(ABL / "_work" / f"locomo_{arm}" /
                                      "convmem" / "*.jsonl"))
             if not x.endswith((".qa.jsonl", ".ingest"))]
        if not g:
            return None
        per = json.loads(open(max(g, key=os.path.getmtime)).readline())["metrics"]["per_qa"]
        want = set(sel["locomo"]["ids"])
        hit = [q.get("f1") or 0 for q in per if q["question"] in want]
        return mean(hit) if hit else None

    if ds == "coral":
        p = ABL / f"coral_{arm}.json"
        if not p.exists():
            return None
        c = next(x for x in json.load(open(p)) if x["condition"] == "syringe")
        got = {d["sample_id"]: d.get("rank") for d in c["details"]}
        # MRR over the pinned draws; a draw that lost gold entirely scores 0.
        vals = [(1.0 / got[s]) if got.get(s) else 0.0
                for s in sel["coral"]["ids"] if s in got]
        return mean(vals) if vals else None

    if ds == "cosql":
        p = ABL / f"cosql_{arm}.jsonl"
        if not p.exists():
            return None
        rows = [json.loads(l) for l in open(p) if l.strip()]
        want = set(sel["cosql"]["ids"])
        a = [r["metrics"].get("accuracy") or 0 for r in rows
             if not r.get("error") and r["task_id"] in want]
        return mean(a) if a else None

    if ds == "tau2":
        p = ABL / f"tau2_{arm}.json"
        if not p.exists():
            return None
        want = set(sel["tau2"]["ids"])
        s = [x for x in json.load(open(p))["simulations"]
             if x.get("reward_info") and x["task_id"] in want]
        if not s:
            return None
        return sum(1 for x in s if strict(x["reward_info"]) >= 1.0) / len(s)

DS = [d for d in ["cosql", "tau2", "coral", "locomo"] if d in sel]
tbl = {a: {d: score(d, a) for d in DS} for a in ARMS}
fmt = lambda v: "—" if v is None else f"{v:.3f}"

print(f"{'Arm':<24}" + "".join(f"{d:>10}" for d in DS))
print("-" * (24 + 10 * len(DS)))
for a in ARMS:
    print(f"{LABEL[a]:<24}" + "".join(f"{fmt(tbl[a][d]):>10}" for d in DS))

print("\\nDELTA vs full  (negative = the component was contributing)")
print(f"{'Arm':<24}" + "".join(f"{d:>10}" for d in DS))
print("-" * (24 + 10 * len(DS)))
for a in ARMS:
    if a == "full":
        continue
    cells = []
    for d in DS:
        v, f0 = tbl[a][d], tbl["full"][d]
        cells.append("—" if v is None or f0 is None else f"{v - f0:+.3f}")
    print(f"{LABEL[a]:<24}" + "".join(f"{c:>10}" for c in cells))

print("\\nn per column: " +
      "  ".join(f"{d}={len(sel[d]['ids'])} {sel[d]['unit']}s" for d in DS))
'''))

A(md("""## §5 · Export

Writes `ablation_table.json` — the numbers, the pinned selection, and the exact
flags each arm flipped, i.e. everything needed to reproduce or audit the table —
plus LaTeX rows for `tab:ablation`.
"""))
A(code(r'''
rows = []
for a in ARMS:
    cells = " & ".join("--" if tbl[a][d] is None else f"{tbl[a][d]:.3f}" for d in DS)
    rows.append(f"{LABEL[a]} & {cells} \\\\")

print("\n".join(rows[:1] + ["\\midrule"] + rows[1:]))

out = ABL / "ablation_table.json"
json.dump({"datasets": DS, "table": tbl, "labels": LABEL, "arms": ARMS,
           "selection": sel, "latex_rows": rows,
           "note": "Ten best-performing units per dataset, selected on the FULL "
                   "system's own successes; every arm scored on the identical "
                   "pinned set. Units differ per dataset: LoCoMo=QA, CORAL=draw, "
                   "CoSQL=dialogue, tau2=task (no per-turn score is recorded for "
                   "the latter two)."},
          open(out, "w"), indent=1, default=str)
print(f"\nwrote {out}")
'''))

nb = {"cells": CELLS,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                  "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
os.makedirs(OUT_DIR, exist_ok=True)
path = os.path.join(OUT_DIR, "A1_ablation.ipynb")
with open(path, "w") as f:
    json.dump(nb, f, indent=1)
print("wrote", path)
