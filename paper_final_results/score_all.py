"""Recompute every number the paper reports, from the files in this folder.

    python paper_final_results/score_all.py

Everything is derived from per-unit records (per_qa / details / simulations),
never from a stored aggregate -- a runner-side aggregation bug then cannot
propagate into the paper. Writes RESULTS.json next to this script.
"""
from __future__ import annotations

import json
import os
from statistics import mean

HERE = os.path.dirname(os.path.abspath(__file__))


def load_multi(path):
    """Read a file holding one or more concatenated JSON documents."""
    dec, s, i, out = json.JSONDecoder(), open(path).read(), 0, []
    while i < len(s):
        while i < len(s) and s[i] in " \n\t\r":
            i += 1
        if i >= len(s):
            break
        o, i = dec.raw_decode(s, i)
        out.append(o)
    return out


def files(sub, prefix):
    d = os.path.join(HERE, sub)
    return sorted(f for f in os.listdir(d) if f.startswith(prefix))


def label(fn):
    return (fn.replace("baseline_", "").replace("syringe_v3", "SYRINGE (v3)")
              .replace(".jsonl", "").replace(".json", ""))


# --------------------------------------------------------------------------
# tau2 -- strict pass@1 = product of reward_breakdown components.
# tau2's own top-level `reward` credits human escalation as success, so it is
# not used. On telecom the two happen to agree, but strict is the contract.
# --------------------------------------------------------------------------
def strict_reward(ri):
    rb = (ri.get("reward_breakdown") if isinstance(ri, dict) else None) or {}
    if not rb:
        return None
    v = 1.0
    for x in rb.values():
        if isinstance(x, (int, float)):
            v *= x
    return v


def score_tau2():
    rows = []
    for fn in files("tau2", ""):
        if not fn.endswith(".json"):
            continue
        sims = json.load(open(os.path.join(HERE, "tau2", fn)))["simulations"]
        # A sim with no reward_breakdown could not be scored -- it counts as a
        # FAILURE, not as absent. Dropping it would shrink the denominator and
        # silently flatter that condition against the ones scored on all 114.
        r = [strict_reward(s.get("reward_info") or {}) or 0.0 for s in sims]
        unscored = sum(1 for s in sims
                       if strict_reward(s.get("reward_info") or {}) is None)
        if not r:
            continue
        rows.append({"condition": label(fn), "n": len(r), "unscored": unscored,
                     "pass@1": sum(1 for x in r if x >= 1.0) / len(r),
                     "avg_reward": mean(r)})
    return sorted(rows, key=lambda x: -x["pass@1"])


# --------------------------------------------------------------------------
# CoSQL-Long -- execution accuracy, averaged over dialogues.
# --------------------------------------------------------------------------
def score_cosql():
    rows = []
    for fn in files("cosql_long", ""):
        if not fn.endswith(".jsonl"):
            continue
        recs = load_multi(os.path.join(HERE, "cosql_long", fn))
        acc = [r["metrics"].get("accuracy") or 0.0 for r in recs if not r.get("error")]
        if not acc:
            continue
        rows.append({"condition": label(fn), "n": len(acc), "accuracy": mean(acc)})
    return sorted(rows, key=lambda x: -x["accuracy"])


# --------------------------------------------------------------------------
# LoCoMo N=1 -- f1 / judge / recall@k recomputed from per_qa.
# recall@k averages ONLY over records that have it; averaging over all 199
# would dilute it with nulls and under-report.
# --------------------------------------------------------------------------
def score_locomo():
    rows = []
    for fn in files("locomo_n1", ""):
        if not fn.endswith(".json"):
            continue
        rec = load_multi(os.path.join(HERE, "locomo_n1", fn))[0]
        pq = (rec.get("metrics") or {}).get("per_qa") or []
        if not pq:
            continue
        rk = [q["recall_at_k"] for q in pq if q.get("recall_at_k") is not None]
        by = {}
        for q in pq:
            by.setdefault(q.get("category") or "unknown", []).append(q)
        # recall@k is only MEANINGFUL for conditions that retrieve a ranked
        # subset. full_history / sliding_window feed every turn, so they score
        # a trivial 1.0; mem0 / zep / resum are not turn-indexed and score 0.0.
        # Flag those rather than let the column be read as a result.
        n_retr = mean(len(q.get("retrieved_evidence_ids") or []) for q in pq)
        comparable = 0 < n_retr < 100

        rows.append({
            "condition": label(fn), "n": len(pq),
            "f1": mean(q.get("f1") or 0.0 for q in pq),
            "judge": mean(q.get("judge") or 0.0 for q in pq),
            "recall_at_k": (mean(rk) if rk else None) if comparable else None,
            "recall_comparable": comparable,
            "mean_retrieved_ids": n_retr,
            "by_category_f1": {c: mean(x.get("f1") or 0.0 for x in v)
                               for c, v in sorted(by.items())},
        })
    return sorted(rows, key=lambda x: -x["f1"])


# --------------------------------------------------------------------------
# CORAL G1 -- r@1, r@5, MRR. Fractional recall: of this draw's gold ids, what
# fraction appear in the top-k. Only r@1/r@5/MRR are reported: `details`
# stores top10 only, so r@20 is not measurable and r@10 saturates.
# --------------------------------------------------------------------------
def score_coral():
    conds = json.load(open(os.path.join(
        HERE, "coral_g1", "coral_g1_v1_all_conditions.json")))
    rows = []
    for c in conds:
        det = [d for d in (c.get("details") or []) if d.get("gold")]
        if not det:
            continue

        def r_at(k):
            v = []
            for d in det:
                gold = set(map(str, d["gold"]))
                top = [str(t) for t in (d.get("top10") or [])][:k]
                v.append(len(gold & set(top)) / len(gold))
            return mean(v)

        rows.append({"condition": c["condition"], "n": len(det),
                     "r@1": r_at(1), "r@5": r_at(5),
                     "mrr": mean((1.0 / d["rank"]) if d.get("rank") else 0.0
                                 for d in det)})
    return sorted(rows, key=lambda x: -x["r@5"])


def table(title, rows, cols, note=""):
    print(f"\n{'=' * 62}\n{title}\n{'=' * 62}")
    if note:
        print(f"{note}\n")
    print(f"{'condition':<22}{'n':>6}" + "".join(f"{c:>11}" for c in cols))
    print("-" * (28 + 11 * len(cols)))
    for r in rows:
        cells = "".join(
            f"{r[c]:>11.4f}" if isinstance(r.get(c), float) else f"{'-':>11}"
            for c in cols)
        star = "  <-- ours" if "SYRINGE" in r["condition"] or r["condition"] == "syringe" else ""
        print(f"{r['condition']:<22}{r['n']:>6}{cells}{star}")


if __name__ == "__main__":
    tau2, cosql, locomo, coral = score_tau2(), score_cosql(), score_locomo(), score_coral()

    table("tau2-bench telecom -- 114 tasks (Syringe v3)", tau2,
          ["pass@1", "avg_reward"],
          "strict pass@1 = product of reward_breakdown. avg_reward is identical\n"
          "because env-assertion rewards are binary -- do not report both.")

    table("CoSQL-Long -- 26 dialogues (Syringe v3)", cosql, ["accuracy"],
          "execution accuracy, averaged over dialogues.")

    table("LoCoMo N=1 interleaved -- 199 QA (Syringe v3)", locomo,
          ["f1", "judge", "recall_at_k"],
          "recomputed from per_qa. recall@k is shown ONLY for conditions that\n"
          "retrieve a ranked subset; '-' means not comparable (full-context\n"
          "conditions trivially score 1.0, non-turn-indexed ones score 0.0).")

    table("CORAL G1 -- 381 scored draws (v1)", coral, ["r@1", "r@5", "mrr"],
          "fractional recall over top-10 lists; r@10/r@20 not reported\n"
          "(details store top10 only, so r@20 is unmeasurable).")

    out = {"tau2_telecom_v3": tau2, "cosql_long_v3": cosql,
           "locomo_n1_v3": locomo, "coral_g1_v1": coral}
    p = os.path.join(HERE, "RESULTS.json")
    json.dump(out, open(p, "w"), indent=1)
    print(f"\nwrote {p}")
