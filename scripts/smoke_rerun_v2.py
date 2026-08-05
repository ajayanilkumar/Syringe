"""Tiny real-API smoke across all four benchmarks + measured cost rates.

Two jobs in one pass:

  1. Confirm each benchmark actually runs end-to-end under the rerun_v2 wiring
     (new db, new result files, granular checkpoints).
  2. Measure the REAL per-unit cost of the CURRENT architecture. Every earlier
     estimate was either a stub measurement (degenerate single-cluster
     clustering) or extrapolated from the old observability store, which
     predates the reference-linking / two-iteration-selection changes. Only a
     real run on today's code can price today's code.

Runs under SYRINGE_RUN_TAG=smoke, so it writes to runs/smoke/ and cannot
contaminate the real campaign's db, results, or tau2 resume namespace.

    python scripts/smoke_rerun_v2.py                 # all four
    python scripts/smoke_rerun_v2.py --only coral    # one
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
os.environ["SYRINGE_RUN_TAG"] = "smoke"
sys.path.insert(0, str(REPO / "notebooks" / "rerun_v2"))
os.chdir(REPO)

try:
    from dotenv import load_dotenv
    load_dotenv(REPO / ".env")
except Exception:
    pass

import _scope as S     # noqa: E402

# Deliberately tiny. Each unit here is one of the units the full run repeats,
# so cost-per-unit measured here extrapolates directly.
SMOKES = {
    "coral":  dict(cap=0.60, args=lambda S_: [
        S.PY, "scripts/run_coral.py", "--data-dir", "data/coral",
        "--sessions", "2", "--group-size", "1", "--conditions", "syringe",
        "--provider", "openai", "--out", str(S.out_path("coral", "smoke_G1.json")),
        "--resume", "--observe"], unit="session", n=2),
    "cosql":  dict(cap=0.60, args=lambda S_: [
        S.PY, "scripts/run_cosql.py", "--mode", "native", "--tasks", "1",
        "--conditions", "syringe", "--provider", "openai", "--model", S.WORK_MODEL,
        "--out", str(S.out_path("cosql", "smoke_native.jsonl")), "--observe"],
        unit="dialogue", n=1),
    "locomo": dict(cap=0.80, args=lambda S_: [
        S.PY, "scripts/run_convmem_local.py", "--dataset", "locomo",
        "--mode", "interleave", "--n-grid", "1", "--max-qa", "3",
        "--max-turns", "20", "--conditions", "syringe", "--ingest-every", "5",
        "--provider", "openai", "--observe"], unit="block(N=1,20turns,3qa)", n=1),
    "tau2":   dict(cap=1.20, args=lambda S_: [
        S.PY_TAU2, "scripts/run_tau2.py", "--domain", "telecom", "--tasks", "1",
        "--conditions", "syringe_agent", "--agent-model", S.AGENT_MODEL,
        "--user-model", S.AGENT_MODEL, "--run-tag", "_smoke",
        "--out", str(S.out_path("tau2", "smoke_telecom.json")),
        "--max-steps", "30", "--observe"], unit="task", n=1),
}


def spend_now(bench):
    f = S.spend_file(bench)
    if not f.exists():
        return {"usd": 0.0, "calls": 0}
    try:
        d = json.loads(f.read_text())
    except json.JSONDecodeError:
        return {"usd": 0.0, "calls": 0}
    return {"usd": d.get("usd", 0.0), "calls": d.get("calls", 0),
            "by_model": d.get("by_model", {})}


def run_one(bench, tail=40):
    spec = SMOKES[bench]
    info = S.activate(bench)
    os.environ["SYRINGE_SPEND_CAP"] = str(spec["cap"])   # tight cap for the smoke
    before = spend_now(bench)
    cmd = [str(c) for c in spec["args"](S)]
    print("\n" + "=" * 78)
    print(f"SMOKE: {bench}   cap ${spec['cap']:.2f}   ({spec['n']} x {spec['unit']})")
    print("=" * 78)
    print("$", " ".join(cmd), flush=True)

    env = {**os.environ,
           "SYRINGE_HOME": str(S.SYRINGE_HOME),
           "SYRINGE_RESULTS_DIR": str(S.RESULTS_DIR),
           "SYRINGE_SPEND_FILE": str(S.spend_file(bench)),
           "SYRINGE_SPEND_CAP": str(spec["cap"]),
           "SYRINGE_OBSERVE": "1",
           "TAU2_DATA_DIR": str(REPO / "data" / "tau2-bench" / "data")}
    t0 = time.time()
    p = subprocess.run(cmd, cwd=str(REPO), env=env, capture_output=True, text=True)
    dur = time.time() - t0
    out = (p.stdout or "") + (p.stderr or "")
    for line in out.splitlines()[-tail:]:
        print("  |", line)
    after = spend_now(bench)
    d_usd = after["usd"] - before["usd"]
    d_calls = after["calls"] - before["calls"]
    ok = p.returncode == 0

    # tau2's agent + user simulator run through litellm, which never touches
    # our meter. tau2 self-reports their cost per simulation, so fold it in --
    # otherwise the reported total is only the Syringe cascade and understates
    # real spend by roughly 3x (this is exactly how an earlier $0.11 report
    # failed to match a $0.30 dashboard).
    external = 0.0
    if bench == "tau2":
        res = S.out_path("tau2", "smoke_telecom.json")
        if res.exists():
            try:
                sims = json.loads(res.read_text()).get("simulations", [])
                external = sum((s.get("agent_cost") or 0) + (s.get("user_cost") or 0)
                               for s in sims)
            except Exception:
                external = 0.0
    total_usd = d_usd + external
    ext_note = f"  (+${external:.4f} litellm agent/user)" if external else ""
    print(f"\n  exit={p.returncode} {'OK' if ok else 'FAILED'}  {dur:.0f}s  "
          f"spend=${total_usd:.4f}{ext_note}  calls={d_calls}")
    return {"benchmark": bench, "ok": ok, "returncode": p.returncode,
            "seconds": round(dur, 1), "usd": round(total_usd, 5),
            "usd_metered": round(d_usd, 5), "usd_external": round(external, 5),
            "calls": d_calls,
            "n_units": spec["n"], "unit": spec["unit"],
            "usd_per_unit": round(total_usd / max(1, spec["n"]), 5),
            "by_model": after.get("by_model", {}),
            "tail": out.splitlines()[-12:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, choices=list(SMOKES))
    args = ap.parse_args()

    names = [args.only] if args.only else ["coral", "cosql", "locomo", "tau2"]
    results = []
    for b in names:
        try:
            results.append(run_one(b))
        except Exception as e:
            print(f"  !! {b} raised {e}")
            results.append({"benchmark": b, "ok": False, "error": str(e)[:200],
                            "usd": 0.0, "calls": 0})

    print("\n" + "=" * 78)
    print("SMOKE SUMMARY")
    print("=" * 78)
    print(f"{'bench':>7} {'ok':>4} {'sec':>6} {'calls':>6} {'usd':>9} {'usd/unit':>10}  unit")
    print("  (usd includes embeddings + tau2's litellm agent/user cost)")
    tot = 0.0
    for r in results:
        tot += r.get("usd", 0.0)
        print(f"{r['benchmark']:>7} {'Y' if r.get('ok') else 'N':>4} "
              f"{r.get('seconds',0):>6.0f} {r.get('calls',0):>6} "
              f"${r.get('usd',0):>8.4f} ${r.get('usd_per_unit',0):>9.4f}  "
              f"{r.get('unit','')}")
    print(f"{'TOTAL':>7} {'':>4} {'':>6} {'':>6} ${tot:>8.4f}")

    out = REPO / "results" / "cost" / "smoke_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(results, open(out, "w"), indent=2)
    print(f"\nwrote {out}")
    return 0 if all(r.get("ok") for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
