"""Merge tau2 probe results back into the main results file.

Why this is needed
------------------
tau2's ``try_resume`` validates a resumed run against the task list stored
INSIDE the results JSON, not against the set of completed simulations. Once a
run is launched with ``--tasks 114`` that file records all 114 task ids, and
any later run over a SUBSET is rejected ("Tasks were removed from the task
set"). Probing a subset therefore has to go to its own file, which strands
those simulations outside the main results.

This merges them back. It is safe only because both files were produced by the
same build against the same environment: the merge refuses to run unless
git_commit, seed, and the environment/agent/user info blocks all match, so two
runs with different configs can never be silently combined into one results
set.

Simulations are keyed by (task_id, trial, seed). The main file wins on
conflict -- a probe is diagnostic, the main run is the record of truth.

    python scripts/merge_tau2_results.py MAIN.json PROBE.json [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

# Differences that make results genuinely incomparable: a different domain,
# agent, or user simulator is a different experiment, full stop.
CRITICAL = ("environment_info", "agent_info", "user_info")

# git_commit is a SOFT mismatch. Two batches can legitimately span a code
# change (this happened: 58 tasks on 689ee4c, 30 on 0e02813 after the
# clustering/summary/narrator fixes). Refusing outright loses the data;
# merging silently loses the provenance. So it is allowed with --allow-commit-
# drift, and every simulation is STAMPED with the commit it ran under, so any
# later analysis can split the file back apart.
SOFT = ("git_commit",)


def key(sim):
    return (sim.get("task_id"), sim.get("trial"), sim.get("seed"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("main"); ap.add_argument("probe")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--allow-commit-drift", action="store_true",
                    help="merge batches that ran on different commits, stamping "
                         "each simulation with the commit it ran under")
    a = ap.parse_args()

    mp, pp = Path(a.main), Path(a.probe)
    m, p = json.loads(mp.read_text()), json.loads(pp.read_text())
    mi, pi = m.get("info") or {}, p.get("info") or {}

    # --- compatibility gate: refuse rather than silently mix configs --------
    problems = []
    for k in CRITICAL:
        if mi.get(k) != pi.get(k):
            problems.append(f"{k} differs")
    for k in ("seed", "max_steps"):
        if mi.get(k) != pi.get(k):
            problems.append(f"{k} differs ({mi.get(k)!r} vs {pi.get(k)!r})")
    drift = [k for k in SOFT if mi.get(k) != pi.get(k)]
    if drift and not a.allow_commit_drift:
        sys.exit("REFUSING TO MERGE — code drift between runs:\n  " +
                 "\n  ".join(f"{k}: {mi.get(k)!r} vs {pi.get(k)!r}" for k in drift) +
                 "\n\nThese batches ran on different code. Pass "
                 "--allow-commit-drift to merge anyway; every simulation will be "
                 "stamped with its commit so the file can be split back apart.")
    if problems:
        sys.exit("REFUSING TO MERGE — incompatible runs:\n  " + "\n  ".join(problems))
    if drift:
        print("WARNING: merging across a code change — "
              f"{mi.get('git_commit','?')[:9]} + {pi.get('git_commit','?')[:9]}. "
              "Simulations are stamped with _git_commit; do NOT report a pooled "
              "number without splitting on it first.")

    have = {key(s) for s in m.get("simulations", [])}
    new = [s for s in p.get("simulations", []) if key(s) not in have]
    dupes = len(p.get("simulations", [])) - len(new)

    # Every probe task must already be in the main task list, or the merged
    # file would describe simulations for tasks it does not declare.
    main_ids = {t["id"] for t in m.get("tasks", [])}
    orphan = sorted({s["task_id"] for s in new} - main_ids)
    if orphan:
        sys.exit(f"REFUSING TO MERGE — {len(orphan)} probe task(s) absent from the "
                 f"main task list, e.g. {orphan[0][:70]}")

    print(f"main : {len(m.get('simulations', []))} sims, {len(main_ids)} tasks declared")
    print(f"probe: {len(p.get('simulations', []))} sims  ->  {len(new)} new, {dupes} already present")
    if a.dry_run:
        print("\n[dry-run] nothing written"); return

    # Stamp provenance BEFORE merging: once combined, there is no other way to
    # tell which simulation came from which build.
    for sim in m.get("simulations", []):
        sim.setdefault("_git_commit", mi.get("git_commit"))
    for sim in new:
        sim["_git_commit"] = pi.get("git_commit")

    if new:
        shutil.copy2(mp, mp.with_suffix(".json.bak"))
        m["simulations"].extend(new)
        # simulation_index, when present, must stay consistent with simulations
        if isinstance(m.get("simulation_index"), list):
            m["simulation_index"] = [
                {"task_id": s.get("task_id"), "trial": s.get("trial"),
                 "seed": s.get("seed")} for s in m["simulations"]]
        mp.write_text(json.dumps(m))
        print(f"\nmerged -> {mp}  (now {len(m['simulations'])} sims; backup at {mp.name}.bak)")
    else:
        print("\nnothing to merge")


if __name__ == "__main__":
    main()
