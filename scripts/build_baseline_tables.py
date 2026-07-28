"""Emit all four benchmark tables as JSON, EXCLUDING Syringe.

Baselines are final; the Syringe arm is being re-run under the new architecture.
This produces the comparison surface the paper needs in the meantime, so the
Syringe row can be dropped in later without recomputing anything else.

Written as a script rather than a notebook cell so it is regenerable and
diffable. Read-only over `Final Evaluation results/`.

CORAL is recomputed from each condition's stored per-turn `details` rather than
read from its aggregate, using one code path for every condition. That is the
same rule the analysis notebook applies, and the reason for it is concrete: a
stored aggregate was once produced by a different metric than its row-mates
(binary hit@k instead of fractional recall@k) and read ~0.20 too high. Excluding
Syringe removes that particular cell, but the rule is what makes the rest
trustworthy.
"""
from __future__ import annotations
import json, re, glob
from collections import defaultdict
from pathlib import Path

FINAL = Path("Final Evaluation results")
OUT = Path("results/paper/baseline_tables.json")
SYRINGE = {"syringe", "syringe_agent"}

PRETTY = {
    "raw": "raw (no context)", "recent_window": "recent window",
    "recent_history": "recent history", "full_history": "full history",
    "sliding_window_k3": "sliding window k=3", "resum": "ReSum",
    "langmem": "LangMem", "llamaindex": "LlamaIndex", "mem0": "Mem0",
    "amem": "A-Mem", "zep": "Zep", "gold_rewrite": "gold rewrite (oracle)",
}
ORACLES = {"gold_rewrite"}          # upper bounds, not competing methods


def _jsonl(p):
    out = []
    for line in open(p):
        line = line.strip()
        if line:
            try: out.append(json.loads(line))
            except json.JSONDecodeError: pass
    return out


def _ranked(rows, key, reverse=True):
    """Attach dense ranks over non-oracle rows; oracles get rank null."""
    live = [r for r in rows if not r.get("is_oracle") and r.get(key) is not None]
    for i, r in enumerate(sorted(live, key=lambda r: r[key], reverse=reverse), 1):
        r["rank"] = i
    for r in rows:
        r.setdefault("rank", None)
        r["n_ranked"] = len(live)
    return sorted(rows, key=lambda r: (r[key] is None, -(r[key] or 0)))


# ---------------------------------------------------------------- B1 CoSQL
def cosql():
    def one(fname):
        by = defaultdict(list)
        for r in _jsonl(FINAL / fname):
            by[r["condition"]].append(r)
        out = {}
        for c, rs in by.items():
            clean = [r for r in rs if not r.get("error")]
            out[c] = {
                "n": len(rs), "errors": len(rs) - len(clean),
                "accuracy": round(sum(r["metrics"]["accuracy"] for r in clean)
                                  / max(1, len(clean)), 4),
            }
            cb = [r["metrics"].get("callback_accuracy") for r in clean
                  if r["metrics"].get("callback_accuracy") is not None]
            if cb:
                out[c]["callback_accuracy"] = round(sum(cb) / len(cb), 4)
        return out

    nat, lng = one("COSQL_NATIVE.jsonl"), one("COSQL_LONG.jsonl")
    rows = []
    for c in sorted(set(nat) | set(lng)):
        if c in SYRINGE:
            continue
        n, l = nat.get(c, {}), lng.get(c, {})
        rows.append({
            "condition": c, "label": PRETTY.get(c, c), "is_oracle": c in ORACLES,
            "native_accuracy": n.get("accuracy"), "native_n": n.get("n"),
            "long_accuracy": l.get("accuracy"), "long_n": l.get("n"),
            "long_callback_accuracy": l.get("callback_accuracy"),
            "interference_delta": (round(l["accuracy"] - n["accuracy"], 4)
                                   if n.get("accuracy") is not None
                                   and l.get("accuracy") is not None else None),
        })
    return {
        "benchmark": "B1 CoSQL",
        "metric": "execution accuracy",
        "regimes": {"native": "control, no interleaving",
                    "long": "interference: callbacks refer to distant turns"},
        "note": ("interference_delta = long - native. The matched pair is the point: "
                 "a method that only wins on `long` because it is generally stronger "
                 "would win on `native` too."),
        "rows": _ranked(rows, "long_accuracy"),
    }


# ---------------------------------------------------------------- B2 LoCoMo
def locomo():
    CATS = ["single_hop", "multi_hop", "temporal", "open_domain", "adversarial"]
    ANSWERABLE = CATS[:-1]
    per = defaultdict(dict)
    for r in _jsonl(FINAL / "LOCOMO_INTERLEAVE.jsonl"):
        m = r.get("metrics") or {}
        if m.get("n_accumulated") is not None:
            per[r["condition"]][m["n_accumulated"]] = m
    grid = sorted({n for v in per.values() for n in v})
    nmax = max(grid)

    rows = []
    for c, byn in per.items():
        if c in SYRINGE:
            continue
        top = byn.get(nmax, {})
        bc = top.get("by_category") or {}
        subs = [bc.get(k, 0.0) for k in ANSWERABLE]
        row = {
            "condition": c, "label": PRETTY.get(c, c), "is_oracle": False,
            "judge_by_n": {str(n): round(byn[n]["reward"], 4) for n in grid if n in byn},
            "f1_by_n": {str(n): round(byn[n]["f1"], 4) for n in grid if n in byn},
            "avg_prompt_tokens_at_max_n": round(top.get("avg_prompt_tokens", 0), 1),
            "by_category_at_max_n": {k: round(bc.get(k, 0.0), 4) for k in CATS},
            "substantive_at_max_n": round(sum(subs) / len(subs), 4),
            "overall_at_max_n": round(top.get("reward", 0), 4),
        }
        if len(grid) > 1 and grid[0] in byn and nmax in byn:
            row["judge_delta_max_minus_min"] = round(
                byn[nmax]["reward"] - byn[grid[0]]["reward"], 4)
        row["degenerate_abstainer"] = row["substantive_at_max_n"] < 0.05
        rows.append(row)

    return {
        "benchmark": "B2 LoCoMo",
        "metric": "LLM-judge accuracy",
        "n_grid": grid,
        "n_qa_per_block": 199,
        "note": ("`overall` is NOT comparable across conditions on its own: the "
                 "adversarial class is unanswerable and scored correct by declining, "
                 "so a condition whose memory has failed still scores ~0.24 by "
                 "abstaining. Use `substantive` (mean over the four answerable "
                 "types). Rows with degenerate_abstainer=true answer essentially "
                 "nothing correctly and should be reported as degenerate rather "
                 "than as competitive baselines."),
        "substantive_definition": f"mean of {ANSWERABLE}",
        "rows": _ranked(rows, "substantive_at_max_n"),
    }


# ---------------------------------------------------------------- B3 tau2
def tau2():
    rows = []
    for p in sorted(glob.glob(str(FINAL / "Tau2" / "tau2_*_telecom.json"))):
        cond = Path(p).stem.replace("tau2_", "").replace("_telecom", "")
        if cond in SYRINGE:
            continue
        sims = json.load(open(p))["simulations"]
        scored = [s for s in sims if s.get("reward_info")]
        rw = [s["reward_info"]["reward"] for s in scored]
        rows.append({
            "condition": cond, "label": PRETTY.get(cond, cond), "is_oracle": False,
            "n": len(sims), "n_scored": len(rw),
            "unscored_infra_errors": len(sims) - len(scored),
            "avg_reward": round(sum(rw) / max(1, len(rw)), 4),
            "pass_at_1": round(sum(1 for r in rw if r >= 1.0) / max(1, len(rw)), 4),
        })
    return {
        "benchmark": "B3 tau2-bench telecom",
        "metric": "task-success reward",
        "note": ("Single continuous sessions (~53 messages, one customer/line), so "
                 "this measures within-conversation tool-state tracking rather than "
                 "cross-session memory."),
        "rows": _ranked(rows, "avg_reward"),
    }


# ---------------------------------------------------------------- B4 CORAL
def coral():
    KS = (5, 10)

    def regime(fname):
        d = {r["condition"]: r for r in json.load(open(FINAL / fname))}
        # recall on turns where EVERY condition stored a complete top-10, so no
        # condition is scored on less evidence than its rivals
        full = [{x["sample_id"] for x in r["details"] if len(x["top10"]) >= max(KS)}
                for r in d.values()]
        sub = set.intersection(*full) if full else set()
        shared = set.intersection(*[{x["sample_id"] for x in r["details"]}
                                    for r in d.values()]) if d else set()
        out = {}
        for c, rec in d.items():
            det = rec["details"]
            rows_r = [x for x in det if x["sample_id"] in sub]
            rows_m = [x for x in det if x["sample_id"] in shared]
            out[c] = {
                **{f"r_at_{k}": round(sum(len(set(x["gold"]) & set(x["top10"][:k]))
                                          / len(x["gold"]) for x in rows_r)
                                      / max(1, len(rows_r)), 4) for k in KS},
                "mrr": round(sum(1.0 / x["rank"] for x in rows_m if x["rank"])
                             / max(1, len(rows_m)), 4),
                "n_recall": len(rows_r), "n_mrr": len(rows_m),
            }
        return out, len(sub), len(shared)

    g1, n1r, n1m = regime("CORAL_G1.json")
    g4, n4r, n4m = regime("CORAL_G4.json")
    rows = []
    for c in sorted(set(g1) | set(g4)):
        if c in SYRINGE:
            continue
        a, b = g1.get(c, {}), g4.get(c, {})
        rows.append({
            "condition": c, "label": PRETTY.get(c, c), "is_oracle": c in ORACLES,
            "native": {k: a.get(k) for k in ("r_at_5", "r_at_10", "mrr")},
            "interleaved": {k: b.get(k) for k in ("r_at_5", "r_at_10", "mrr")},
            "interleaved_r_at_10": b.get("r_at_10"),
            "interference_delta_r_at_10": (
                round(b["r_at_10"] - a["r_at_10"], 4)
                if a.get("r_at_10") is not None and b.get("r_at_10") is not None else None),
        })
    return {
        "benchmark": "B4 CORAL",
        "metric": "fractional recall@k = |gold n top_k| / |gold|, and MRR",
        "regimes": {"native": "group size 1", "interleaved": "group size 4"},
        "scoring": ("Recomputed from each condition's per-turn details through ONE "
                    "code path, never read from the stored aggregate. Recall uses "
                    "turns where every condition has a complete top-10; MRR uses all "
                    "shared turns, since rank is recorded on every row."),
        "n_turns": {"native_recall": n1r, "native_mrr": n1m,
                    "interleaved_recall": n4r, "interleaved_mrr": n4m},
        "rows": _ranked(rows, "interleaved_r_at_10"),
    }


def main():
    doc = {
        "generated_from": str(FINAL),
        "excludes": sorted(SYRINGE),
        "why_excluded": ("Baselines are final. The Syringe arm is being re-run under "
                         "the new retrieval architecture, so its rows are omitted "
                         "rather than reported stale."),
        "conventions": {
            "rank": "dense rank among non-oracle conditions, 1 = best",
            "is_oracle": "upper bound (e.g. a human standalone rewrite), excluded from ranks",
        },
        "benchmarks": [cosql(), locomo(), tau2(), coral()],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, indent=2))
    print(f"wrote {OUT}")
    for b in doc["benchmarks"]:
        live = [r for r in b["rows"] if not r.get("is_oracle")]
        print(f"  {b['benchmark']:<24} {len(b['rows'])} rows ({len(live)} ranked)")


if __name__ == "__main__":
    main()
