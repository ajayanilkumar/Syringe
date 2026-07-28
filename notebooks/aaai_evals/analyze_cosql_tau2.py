"""Recompute CoSQL + tau2 aggregates from the raw per-task records.

Writes notebooks/aaai_evals/results_snapshots/cosql_tau2_agg.json.

Everything here is derived from the detail fields, never from a runner-level
aggregate, so a scoring bug in one condition's runner cannot leak into the paper.
"""
import collections
import glob
import json
import os
import random

RES = "/Users/anilrao/Documents/GitHub/Syringe/Final Evaluation results"
OUT = os.path.join(os.path.dirname(__file__), "results_snapshots", "cosql_tau2_agg.json")

ORDER = [
    "full_history", "recent_history", "sliding_window_k3", "resum", "langmem",
    "llamaindex", "mem0", "amem", "zep", "syringe",
]


def load_jsonl(path):
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


# --------------------------------------------------------------------------- #
# CoSQL
# --------------------------------------------------------------------------- #
def cosql():
    native = load_jsonl(os.path.join(RES, "COSQL_NATIVE.jsonl"))
    long_ = load_jsonl(os.path.join(RES, "COSQL_LONG.jsonl"))

    nat_by = collections.defaultdict(list)
    for r in native:
        nat_by[r["condition"]].append(r)
    lng_by = collections.defaultdict(list)
    for r in long_:
        lng_by[r["condition"]].append(r)

    # the long split only covers 15 of the dev DBs; match native to those DBs so
    # the native->long delta is a like-for-like comparison
    long_dbs = {r["metrics"]["db"] for r in long_}

    out = {}
    for cond in ORDER:
        nat = nat_by[cond]
        lng = lng_by[cond]
        nat_m = [r for r in nat if r["metrics"]["db"] in long_dbs]

        cbs = [cb for r in lng for cb in r["metrics"].get("callbacks", [])]
        sic = [cb["source_in_context"] for cb in cbs if cb["source_in_context"] is not None]

        mean = lambda xs: sum(xs) / len(xs) if xs else None
        out[cond] = {
            "native_acc": mean([r["metrics"]["accuracy"] for r in nat]),
            "native_acc_matched_db": mean([r["metrics"]["accuracy"] for r in nat_m]),
            "long_acc": mean([r["metrics"]["accuracy"] for r in lng]),
            "native_tok": mean([r["metrics"]["avg_prompt_tokens"] for r in nat]),
            "long_tok": mean([r["metrics"]["avg_prompt_tokens"] for r in lng]),
            "callback_acc": sum(cb["correct"] for cb in cbs) / len(cbs),
            "callback_recall_at_k": (sum(sic) / len(sic)) if sic else None,
            "n_callbacks": len(cbs),
            "n_native": len(nat),
            "n_long": len(lng),
            "per_task_long": {r["task_id"]: r["metrics"]["accuracy"] for r in lng},
            "callbacks": [
                {"distance": cb["distance"], "correct": bool(cb["correct"])} for cb in cbs
            ],
        }
        out[cond]["interference_delta"] = out[cond]["long_acc"] - out[cond]["native_acc_matched_db"]
        out[cond]["interference_rel"] = (
            out[cond]["interference_delta"] / out[cond]["native_acc_matched_db"] * 100
        )
    return out


def paired_stats(cosql_agg, ref="syringe", n_perm=20000, seed=0):
    """Paired permutation test + bootstrap CI on the 26 CoSQL-Long tasks."""
    rng = random.Random(seed)
    tids = sorted(cosql_agg[ref]["per_task_long"])
    stats = {}
    for cond in ORDER:
        if cond == ref:
            continue
        d = [cosql_agg[ref]["per_task_long"][t] - cosql_agg[cond]["per_task_long"][t] for t in tids]
        obs = sum(d) / len(d)
        hits = sum(
            1 for _ in range(n_perm)
            if abs(sum(x * rng.choice((1, -1)) for x in d) / len(d)) >= abs(obs)
        )
        boots = sorted(sum(rng.choices(d, k=len(d))) / len(d) for _ in range(5000))
        stats[cond] = {
            "mean_diff": obs,
            "p_perm": hits / n_perm,
            "ci95": [boots[124], boots[4874]],
            "wins": sum(1 for x in d if x > 1e-9),
            "ties": sum(1 for x in d if abs(x) <= 1e-9),
            "losses": sum(1 for x in d if x < -1e-9),
            "per_task_diff": {t: cosql_agg[ref]["per_task_long"][t] - cosql_agg[cond]["per_task_long"][t] for t in tids},
        }
    return stats


# --------------------------------------------------------------------------- #
# tau^2-bench
# --------------------------------------------------------------------------- #
def strict_reward(reward_info):
    """tau^2 composes reward as the product of the components in reward_basis.

    We recompute it from reward_breakdown rather than trusting the top-level
    `reward` field, which is inconsistent in one of the runs (see README note).
    A simulation that terminated before scoring has no breakdown and scores 0.
    """
    rb = reward_info.get("reward_breakdown") or {}
    if not rb:
        return 0.0, False
    p = 1.0
    for v in rb.values():
        p *= v
    return p, True


def tau2():
    out = {}
    for path in sorted(glob.glob(os.path.join(RES, "Tau2", "tau2_*.json"))):
        cond = os.path.basename(path)[len("tau2_"):-len("_telecom.json")]
        cond = "syringe" if cond == "syringe_agent" else cond
        with open(path) as fh:
            d = json.load(fh)
        sims = d["simulations"]

        rep, rec, mism = [], [], []
        env_met = env_n = act_ok = act_n = db_ok = db_n = 0
        transfers = tool_errs = tool_calls = msgs = 0
        prompt_toks = []
        for s in sims:
            ri = s["reward_info"]
            r_strict, scored = strict_reward(ri)
            rep.append(ri["reward"])
            rec.append(r_strict)
            if scored and abs(r_strict - ri["reward"]) > 1e-9:
                mism.append({"task_id": s["task_id"], "reported": ri["reward"],
                             "strict": r_strict, "termination": s["termination_reason"]})
            for e in ri.get("env_assertions") or []:
                env_met += bool(e["met"])
            env_n += len(ri.get("env_assertions") or [])
            for a in ri.get("action_checks") or []:
                act_ok += bool(a["action_match"])
            act_n += len(ri.get("action_checks") or [])
            if ri.get("db_check") is not None:
                db_ok += bool(ri["db_check"]["db_match"])
                db_n += 1
            transfers += any(
                tc["name"] == "transfer_to_human_agents"
                for m in s["messages"] if m.get("tool_calls") for tc in m["tool_calls"]
            )
            tool_errs += sum(1 for m in s["messages"] if m.get("role") == "tool" and m.get("error"))
            tool_calls += sum(len(m.get("tool_calls") or []) for m in s["messages"])
            msgs += len(s["messages"])
            ap = [m["usage"]["prompt_tokens"] for m in s["messages"]
                  if m.get("role") == "assistant" and m.get("usage")]
            if ap:
                prompt_toks.append(sum(ap) / len(ap))

        n = len(sims)
        out[cond] = {
            "n_sims": n,
            "reward_reported": sum(rep) / n,
            "pass1_reported": sum(1 for r in rep if r == 1.0) / n,
            "reward_strict": sum(rec) / n,
            "pass1_strict": sum(1 for r in rec if r == 1.0) / n,
            "mismatches": mism,
            "env_assert_rate": env_met / env_n,
            "n_env_assertions": env_n,
            "action_match_rate": act_ok / act_n,
            "n_action_checks": act_n,
            "db_match_rate": db_ok / db_n if db_n else None,
            "transfer_rate": transfers / n,
            "tool_errors_per_sim": tool_errs / n,
            "tool_calls_per_sim": tool_calls / n,
            "tool_error_rate": tool_errs / tool_calls,
            "msgs_per_sim": msgs / n,
            "avg_prompt_tokens": sum(prompt_toks) / len(prompt_toks),
        }
    return out


if __name__ == "__main__":
    agg = {"cosql": cosql(), "tau2": tau2()}
    agg["cosql_paired"] = paired_stats(agg["cosql"])
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump(agg, fh, indent=1)
    print("wrote", OUT)

    print("\n--- CoSQL ---")
    print(f'{"cond":20}{"native":>8}{"long":>8}{"delta":>8}{"rel%":>8}{"cb_acc":>8}{"cb_R@k":>8}{"tok_L":>9}')
    for c in ORDER:
        v = agg["cosql"][c]
        rk = f'{v["callback_recall_at_k"]:.3f}' if v["callback_recall_at_k"] is not None else "n/a"
        print(f'{c:20}{v["native_acc"]:8.3f}{v["long_acc"]:8.3f}'
              f'{v["interference_delta"]:8.3f}{v["interference_rel"]:8.1f}'
              f'{v["callback_acc"]:8.3f}{rk:>8}{v["long_tok"]:9.0f}')

    print("\n--- tau2 ---")
    print(f'{"cond":20}{"rep_R":>8}{"rep_p@1":>9}{"str_R":>8}{"str_p@1":>9}'
          f'{"env":>7}{"act":>7}{"xfer":>7}{"mism":>6}')
    for c in ORDER:
        v = agg["tau2"][c]
        print(f'{c:20}{v["reward_reported"]:8.3f}{v["pass1_reported"]:9.3f}'
              f'{v["reward_strict"]:8.3f}{v["pass1_strict"]:9.3f}'
              f'{v["env_assert_rate"]:7.3f}{v["action_match_rate"]:7.3f}'
              f'{v["transfer_rate"]:7.3f}{len(v["mismatches"]):6d}')
