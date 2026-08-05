"""Shared scope for the Syringe-only rerun across all four benchmarks.

ONE place defines what this rerun is, so the four notebooks cannot drift apart
or accidentally write into the previous campaign's files.

Isolation (the whole point of this module)
------------------------------------------
Everything this rerun touches is namespaced by ``RUN_TAG``:

* ``SYRINGE_HOME``        -> ``runs/<tag>/syringe_home``  => a BRAND-NEW
  ``observability.db``. The repo's existing ``.syringe/observability.db``
  (5591 sessions from prior campaigns) is left untouched and, critically, is
  not mixed into this rerun's traces.
* ``SYRINGE_RESULTS_DIR`` -> ``runs/<tag>/results``       => new checkpoint
  files for the convmem/LoCoMo driver (which resolves its own paths from
  this var).
* Explicit ``--out`` paths for CORAL / CoSQL / tau2, whose drivers do not
  read that var.
* tau2 additionally gets ``--run-tag``: tau2 keeps its OWN internal resume
  checkpoint keyed by ``save_to``, so without a distinct tag ``auto_resume``
  would silently skip tasks completed by an earlier run.

Resumability contract
---------------------
Every benchmark here checkpoints at a granularity finer than "the whole run",
so an interrupt loses at most the in-flight unit and never a completed one:

* tau2   — per task, in tau2's own checkpoint (``auto_resume``).
* CoSQL  — per dialogue (``JSONLCheckpoint``, fsync'd per line).
* LoCoMo — per QA within a block, AND per ``--ingest-every`` turns during
  ingest (a serialized memory snapshot; ingest is the expensive half).
* CORAL  — per session, via a sidecar progress file, plus per condition in
  ``--out``.

Re-running a cell always resumes; it never restarts from zero.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

# --------------------------------------------------------------------- tag --
# Bump this to start a genuinely clean campaign (new DB, new results, new tau2
# resume namespace). Keep it to resume the current one.
# Overridable so a cheap smoke run (SYRINGE_RUN_TAG=smoke) gets its own db,
# results and tau2 resume namespace, and cannot contaminate the real campaign.
RUN_TAG = os.environ.get("SYRINGE_RUN_TAG", "v3")

REPO = Path(__file__).resolve().parents[2]
RUN_ROOT = REPO / "runs" / RUN_TAG
SYRINGE_HOME = RUN_ROOT / "syringe_home"          # -> observability.db
RESULTS_DIR = RUN_ROOT / "results"                # -> checkpoints + result JSON
OBS_DB = SYRINGE_HOME / "observability.db"

# Interpreters. tau2 lives in its OWN venv (its dependency set conflicts with
# the main one), so driving it with .venv would fail at `import tau2`. Every
# other benchmark runs in .venv.
PY = str(REPO / ".venv" / "bin" / "python")
PY_TAU2 = str(REPO / ".venv-tau2" / "bin" / "python")


def python_for(benchmark: str) -> str:
    return PY_TAU2 if benchmark == "tau2" else PY

# ------------------------------------------------------------------ models --
# Pinned here so all four benchmarks are comparable and the cost model has a
# single source of truth.
PROVIDER = "openai"
AGENT_MODEL = "gpt-5.4-mini"      # tau2 agent + user simulator
WORK_MODEL = "gpt-5.4-nano"       # cosql/coral/locomo agent tier

# ------------------------------------------------------------------- scope --
# The exact experimental surface of this rerun. Syringe ONLY — no baselines;
# every baseline number is reused from the published results.
# PARITY WITH THE PUBLISHED BASELINES. Every number here was read back out of
# "Final Evaluation results/" rather than chosen — a Syringe-only rerun is only
# meaningful if it is scored on the same data, at the same lengths, with the
# same metrics as the baselines it will be compared against.
#
#   LoCoMo  baselines: n_turns 419 / 1288 / 2788 at N=1/3/6, n_qa 199
#           => max_turns 500 (>= the largest per-sample length, so NOTHING is
#              truncated and no QA becomes unanswerable), max_qa 199.
#   CORAL   baselines: BOTH groups ran --sessions 200.
#           G1 -> 381 scored turns across the 181 of those 200 sessions that
#           carry gold (the other 19 have none, so they never reach `details`
#           — reading 181 off the details undercounts the sweep by 45 turns).
#           G4 -> 3778 scored turns across all 200 interleaved sessions.
#   CoSQL   baselines: native 292 dialogues, long 26 sessions.
#   tau2    baselines: 114 telecom tasks — already matched.
SCOPE = {
    "tau2":   {"domain": "telecom", "tasks": 114, "conditions": "syringe_agent"},
    "cosql":  {"modes": ["native", "long"], "tasks": {"native": 292, "long": 26},
               "conditions": "syringe"},
    "locomo": {"n_grid": [1, 3, 6], "max_qa": 199, "max_turns": 500,
               "conditions": "syringe", "ingest_every": 25},
    "coral":  {"groups": {"G1": 1, "G4": 4},
               "sessions": {"G1": 200, "G4": 200}, "conditions": "syringe"},
}

# Per-benchmark hard spend caps (USD).
#
# SAFETY NETS at ~1.6x the measured forecast, not predictions. The forecast
# (scripts/cost_forecast.py, fitted to a real smoke on this code) at PUBLICATION
# PARITY is coral $25.55 / locomo $15.75 / tau2 $8.49 / cosql $6.84 = $56.64.
# Headroom is ~1.8x each, summing to $109 against a ~$110 ceiling ($84 budget
# plus the $20-30 of extra headroom authorised). Sized as an aggregate on
# purpose: these notebooks run in PARALLEL, so four caps that each look
# reasonable in isolation can overspend together.
# Known risks they must absorb: tau2 task length (two measured tasks differed
# 3.6x) and cluster saturation inflating LoCoMo draws at N=6. A cap firing
# means a risk materialised -- inspect before raising it, and if you raise one,
# lower another to keep the sum under budget.
CAPS_USD = {"coral": 45.0, "locomo": 30.0, "tau2": 20.0, "cosql": 14.0}


# ------------------------------------------------------------------- paths --
def out_path(benchmark: str, *parts: str) -> Path:
    """Result/checkpoint path for a benchmark, inside this run's namespace."""
    p = RESULTS_DIR / benchmark
    p.mkdir(parents=True, exist_ok=True)
    return p / ("_".join(parts) if parts else f"{benchmark}.json")


def activate(benchmark: str) -> dict:
    """Point this process at the rerun's OWN db + results dirs.

    Call once per notebook, in the setup cell, BEFORE importing anything from
    ``syringe`` — the store resolves its db path from ``SYRINGE_HOME`` at
    import/first-use, so setting it afterwards can leave a stale handle bound
    to the default ``.syringe/`` db.
    """
    SYRINGE_HOME.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["SYRINGE_HOME"] = str(SYRINGE_HOME)
    os.environ["SYRINGE_RESULTS_DIR"] = str(RESULTS_DIR)
    os.environ["SYRINGE_OBSERVE"] = "1"
    os.environ["SYRINGE_LLM_PROVIDER"] = PROVIDER
    # Per-benchmark USD tally + hard cap, picked up automatically by every
    # driver via syringe.eval's auto-install (see syringe/eval/spend.py).
    os.environ["SYRINGE_SPEND_FILE"] = str(spend_file(benchmark))
    if CAPS_USD.get(benchmark):
        os.environ["SYRINGE_SPEND_CAP"] = str(CAPS_USD[benchmark])
    # tau2 resolves its domain/task files from this at import time; the driver
    # sets its own default, but preflight/inspection subprocesses need it too.
    os.environ.setdefault("TAU2_DATA_DIR", str(REPO / "data" / "tau2-bench" / "data"))
    os.chdir(REPO)
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    return {"benchmark": benchmark, "run_tag": RUN_TAG, "repo": REPO,
            "syringe_home": SYRINGE_HOME, "results_dir": RESULTS_DIR,
            "observability_db": OBS_DB, "cap_usd": CAPS_USD.get(benchmark),
            "spend_file": spend_file(benchmark), "scope": SCOPE.get(benchmark),
            "python": python_for(benchmark)}


def spend_file(benchmark: str) -> Path:
    """Persisted USD tally for one benchmark (survives interrupts/resumes)."""
    p = RESULTS_DIR / "spend"
    p.mkdir(parents=True, exist_ok=True)
    return p / f"{benchmark}.json"


def spend(benchmark: str | None = None) -> dict:
    """Spend so far: one benchmark, or the whole campaign when called bare.

    Reads the persisted tallies rather than live state, so it is safe to call
    from a second kernel while a run is in flight.
    """
    names = [benchmark] if benchmark else list(CAPS_USD)
    out, total = {}, 0.0
    for b in names:
        f = spend_file(b)
        if f.exists():
            try:
                d = json.loads(f.read_text())
            except json.JSONDecodeError:
                d = {}
            usd, calls = d.get("usd", 0.0), d.get("calls", 0)
        else:
            usd, calls = 0.0, 0
        out[b] = {"usd": round(usd, 4), "calls": calls, "cap": CAPS_USD.get(b)}
        total += usd
    out["TOTAL"] = {"usd": round(total, 4),
                    "calls": sum(v["calls"] for k, v in out.items() if k != "TOTAL"),
                    "cap": round(sum(CAPS_USD.values()), 2)}
    return out


def banner(info: dict) -> None:
    print(f"benchmark        : {info['benchmark']}")
    print(f"run tag          : {info['run_tag']}")
    print(f"observability db : {info['observability_db']}"
          f"{'  (new)' if not Path(info['observability_db']).exists() else ''}")
    print(f"results dir      : {info['results_dir']}")
    print(f"spend cap        : ${info['cap_usd']:.2f}")
    print(f"interpreter      : {info['python']}")
    print(f"scope            : {json.dumps(info['scope'])}")
    if not Path(info["python"]).exists():
        print(f"  !! MISSING interpreter — this benchmark cannot run")


# --------------------------------------------------------------------- run --
def run(cmd) -> int:
    """Stream a driver, forwarding output live.

    SAFE TO INTERRUPT. Stopping the kernel sends SIGINT to the child, which
    flushes its checkpoint and exits; re-running the cell resumes from the
    last completed unit. Never returns silently on failure — a non-zero exit
    is printed so a dead run isn't mistaken for a finished one.
    """
    cmd = [str(c) for c in cmd]
    print("$", " ".join(cmd), flush=True)
    env = {**os.environ,
           "SYRINGE_HOME": str(SYRINGE_HOME),
           "SYRINGE_RESULTS_DIR": str(RESULTS_DIR),
           "SYRINGE_OBSERVE": "1",
           "TAU2_DATA_DIR": os.environ.get(
               "TAU2_DATA_DIR", str(REPO / "data" / "tau2-bench" / "data"))}
    try:
        p = subprocess.Popen(cmd, cwd=str(REPO), env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, bufsize=1)
        for line in p.stdout:
            print(line, end="", flush=True)
        rc = p.wait()
    except KeyboardInterrupt:
        p.send_signal(2)            # let the driver flush its checkpoint
        p.wait()
        print("\n[interrupted] checkpoint flushed — re-run this cell to resume.")
        return 130
    print(f"\n[exit {rc}]" + ("" if rc == 0 else "  <-- FAILED, see output above"))
    return rc


# ------------------------------------------------------------------- state --
def db_stats() -> dict:
    """Sessions/turns captured in THIS run's observability db (0 if untouched)."""
    import sqlite3
    if not OBS_DB.exists():
        return {"db": str(OBS_DB), "exists": False, "sessions": 0, "turns": 0}
    con = sqlite3.connect(str(OBS_DB))
    try:
        n_s = con.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
        n_t = con.execute("SELECT COUNT(*) FROM turns").fetchone()[0]
        by = con.execute("SELECT label, COUNT(*) FROM sessions "
                         "GROUP BY label ORDER BY 2 DESC LIMIT 12").fetchall()
    except sqlite3.OperationalError:
        return {"db": str(OBS_DB), "exists": True, "sessions": 0, "turns": 0}
    finally:
        con.close()
    return {"db": str(OBS_DB), "exists": True, "sessions": n_s, "turns": n_t,
            "by_label": by}


def ckpt_progress(path) -> dict:
    """How far a JSONL checkpoint has got, without loading the harness."""
    p = Path(path)
    if not p.exists():
        return {"path": str(p), "exists": False, "done": 0}
    rows, by_cond = 0, {}
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue                      # tolerate a torn final line
        rows += 1
        by_cond[d.get("condition", "?")] = by_cond.get(d.get("condition", "?"), 0) + 1
    return {"path": str(p), "exists": True, "done": rows, "by_condition": by_cond}
