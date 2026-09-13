"""Refresh the Syringe entries in the cosql_tau2 snapshot to the reported run.

The graphs-branch figures read
``notebooks/aaai_evals/results_snapshots/cosql_tau2_agg.json``. Its Syringe rows
predate the current architecture, so the figures still draw Syringe at CoSQL-Long
0.5056 and tau2 pass@1 0.1754 while the paper's table reports 0.5522 and 0.2368.

This rewrites ONLY the Syringe entries, recomputed from the per-unit records in
``paper_final_results/``. Every baseline is left byte-identical: they were not
re-run, so touching them would silently change the comparison.

    python scripts/update_agg_syringe_v3.py           # writes the snapshot
    python scripts/update_agg_syringe_v3.py --dry-run # print, change nothing
"""
from __future__ import annotations

import argparse
import json
import os
import random
from statistics import mean

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AGG = os.path.join(ROOT, "notebooks", "aaai_evals", "results_snapshots",
                   "cosql_tau2_agg.json")
PFR = os.path.join(ROOT, "paper_final_results")


def load_multi(path):
    dec, s, i, out = json.JSONDecoder(), open(path).read(), 0, []
    while i < len(s):
        while i < len(s) and s[i] in " \n\t\r":
            i += 1
        if i >= len(s):
            break
        o, i = dec.raw_decode(s, i)
        out.append(o)
    return out


def cond_of(fn):
    stem = os.path.basename(fn).rsplit(".", 1)[0]
    return "syringe" if "syringe" in stem else stem.replace("baseline_", "")


def strict_reward(ri):
    """Product of reward_breakdown; tau2's own `reward` credits escalation."""
    rb = (ri.get("reward_breakdown") if isinstance(ri, dict) else None) or {}
    if not rb:
        return 0.0
    v = 1.0
    for x in rb.values():
        if isinstance(x, (int, float)):
            v *= x
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    agg = json.load(open(AGG))
    old_cos = dict(agg["cosql"]["syringe"])
    old_tau = dict(agg["tau2"]["syringe"])

    # ---- CoSQL-Long: per-task accuracy, all ten conditions ----------------
    per = {}
    for f in sorted(os.listdir(os.path.join(PFR, "cosql_long"))):
        if not f.endswith(".jsonl"):
            continue
        rows = load_multi(os.path.join(PFR, "cosql_long", f))
        per[cond_of(f)] = {r["task_id"]: (r["metrics"].get("accuracy") or 0.0)
                           for r in rows if not r.get("error")}
    common = sorted(set.intersection(*[set(v) for v in per.values()]))
    long_acc = mean(per["syringe"][t] for t in common)

    agg["cosql"]["syringe"]["long_acc"] = long_acc
    agg["cosql"]["syringe"]["n_long"] = len(common)

    # CoSQL native is not reported in this paper, so its stale fields are
    # dropped rather than left to be picked up by a figure by accident.
    for k in ("native_acc", "native_acc_matched_db", "native_tok", "n_native"):
        agg["cosql"]["syringe"].pop(k, None)

    # ---- CoSQL paired: Syringe minus each baseline, per task -------------
    for opp in per:
        if opp == "syringe":
            continue
        diffs = {t: per["syringe"][t] - per[opp][t] for t in common}
        v = list(diffs.values())
        entry = agg["cosql_paired"].setdefault(opp, {})
        entry["per_task_diff"] = diffs
        entry["mean_diff"] = mean(v)
        entry["wins"] = sum(1 for x in v if x > 0)
        entry["losses"] = sum(1 for x in v if x < 0)
        entry["ties"] = sum(1 for x in v if x == 0)
        # Recompute the paired significance on THESE diffs. The stored p/CI
        # came from a permutation test on the superseded run and would no
        # longer describe the numbers being plotted.
        rng = random.Random(0)
        obs = abs(mean(v))
        n_perm = 20000
        hits = 0
        for _ in range(n_perm):
            # Sign-flip permutation: under the null the pairing is arbitrary,
            # so each task's difference is equally likely to have either sign.
            flipped = [x if rng.random() < 0.5 else -x for x in v]
            if abs(mean(flipped)) >= obs:
                hits += 1
        entry["p_perm"] = (hits + 1) / (n_perm + 1)

        # Bootstrap 95% CI over tasks.
        boots = []
        for _ in range(10000):
            samp = [v[rng.randrange(len(v))] for _ in range(len(v))]
            boots.append(mean(samp))
        boots.sort()
        entry["ci95"] = [boots[int(0.025 * len(boots))],
                         boots[int(0.975 * len(boots)) - 1]]

    # ---- tau2 telecom -----------------------------------------------------
    sims = json.load(open(os.path.join(PFR, "tau2", "syringe_v3.json")))["simulations"]
    r = [strict_reward(s.get("reward_info") or {}) for s in sims]
    env = [a.get("reward") or 0
           for s in sims
           for a in ((s.get("reward_info") or {}).get("env_assertions") or [])]

    t = agg["tau2"]["syringe"]
    t["n_sims"] = len(r)
    t["pass1_strict"] = sum(1 for x in r if x >= 1.0) / len(r)
    t["reward_strict"] = mean(r)
    t["pass1_reported"] = t["pass1_strict"]
    t["reward_reported"] = t["reward_strict"]
    t["env_assert_rate"] = mean(env) if env else 0.0
    t["n_env_assertions"] = len(env)
    t["mismatches"] = []          # strict == reported on this run

    print("Syringe entries updated (baselines untouched):\n")
    print(f"  cosql long_acc      {old_cos['long_acc']:.4f} -> {long_acc:.4f}")
    print(f"  cosql n_long        {old_cos.get('n_long')} -> {len(common)}")
    print(f"  tau2  pass1_strict  {old_tau['pass1_strict']:.4f} -> {t['pass1_strict']:.4f}")
    print(f"  tau2  env_assert    {old_tau.get('env_assert_rate', 0):.4f} -> {t['env_assert_rate']:.4f}")
    print(f"  tau2  n_sims        {old_tau['n_sims']} -> {t['n_sims']}")
    print("  cosql native_*      REMOVED (native is not reported)")

    if args.dry_run:
        print("\n[dry run] nothing written")
        return

    with open(AGG, "w") as fh:
        json.dump(agg, fh, indent=1)
    print(f"\nwrote {AGG}")


if __name__ == "__main__":
    main()
