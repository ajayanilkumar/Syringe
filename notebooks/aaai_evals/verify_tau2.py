"""Standalone cross-check of every tau^2 number reported for the paper.

Reads only "Final Evaluation results/Tau2/tau2_*_telecom.json" and depends on
nothing else in the repo, so it can be diffed against analyze_cosql_tau2.py
independently.  Run:  python verify_tau2.py

THE SCORING RULE
----------------
tau^2 composes a task's reward as the product of the components named in
`reward_info.reward_basis`, whose values are in `reward_info.reward_breakdown`:

    reward = prod(reward_breakdown.values())

We recompute that product rather than reading `reward_info.reward`.  The two
agree for every simulation in all nine baseline files; they disagree in the
syringe file only, which is why the scalar is not trustworthy as a common
measure.  A simulation that terminated before scoring has reward_basis=None and
reward_breakdown=None; it counts as 0.0 (it is a failed episode, not an absent
one).  Section 5 reports the sensitivity of every number to that one choice.
"""
import collections
import glob
import json
import os

RES = "/Users/anilrao/Documents/GitHub/Syringe/Final Evaluation results/Tau2"
ORDER = ["full_history", "recent_history", "sliding_window_k3", "resum",
         "langmem", "llamaindex", "mem0", "amem", "zep", "syringe_agent"]
EPS = 1e-9


# --------------------------------------------------------------------------- #
# THE ENTIRE SCORING RULE
# --------------------------------------------------------------------------- #
def strict_reward(reward_info):
    """Return (reward, was_scored). reward = product over the reward basis."""
    rb = reward_info.get("reward_breakdown") or {}
    if not rb:
        return 0.0, False
    p = 1.0
    for v in rb.values():
        p *= v
    return p, True


def load(cond):
    with open(os.path.join(RES, f"tau2_{cond}_telecom.json")) as fh:
        return json.load(fh)["simulations"]


def made_transfer(sim):
    return any(tc["name"] == "transfer_to_human_agents"
               for m in sim["messages"] if m.get("tool_calls")
               for tc in m["tool_calls"])


def rule(sec, text):
    print(f"\n{'=' * 78}\n{sec}. {text}\n{'=' * 78}")


# --------------------------------------------------------------------------- #
def main():
    sims = {c: load(c) for c in ORDER}

    rule(1, "HEADLINE: reported scalar vs. recomputed product")
    print(f'{"condition":20}{"n":>5}{"reported":>10}{"strict":>9}'
          f'{"p@1 rep":>9}{"p@1 str":>9}{"mismatch":>10}')
    for c in ORDER:
        rep = [s["reward_info"]["reward"] for s in sims[c]]
        strict = [strict_reward(s["reward_info"])[0] for s in sims[c]]
        mm = sum(1 for s in sims[c]
                 if strict_reward(s["reward_info"])[1]
                 and abs(strict_reward(s["reward_info"])[0]
                         - s["reward_info"]["reward"]) > EPS)
        n = len(sims[c])
        print(f"{c:20}{n:5d}{sum(rep)/n:10.4f}{sum(strict)/n:9.4f}"
              f'{sum(1 for r in rep if r == 1.0)/n:9.4f}'
              f'{sum(1 for r in strict if r == 1.0)/n:9.4f}{mm:10d}')

    rule(2, "EVERY DISTINCT (breakdown, detail, scalar) COMBINATION")
    print("If the scalar were sound, `reward` would equal rbENV x rbACT in "
          "every row.\nallenv/allact recompute the components straight from "
          "the assertion lists,\nindependently of reward_breakdown.\n")
    for c in ORDER:
        combos = collections.Counter()
        for s in sims[c]:
            ri = s["reward_info"]
            rb = ri.get("reward_breakdown")
            if not rb:
                continue
            envs = ri.get("env_assertions") or []
            acts = ri.get("action_checks") or []
            combos[(
                tuple(ri.get("reward_basis") or ()),
                rb.get("ENV_ASSERTION"),
                1.0 if envs and all(e["met"] for e in envs) else 0.0,
                rb.get("ACTION"),
                1.0 if acts and all(a["action_match"] for a in acts) else 0.0,
                ri["reward"],
            )] += 1
        print(f"-- {c}")
        for (basis, rbe, alle, rba, alla, rew), k in sorted(
                combos.items(), key=lambda kv: -kv[1]):
            prod = (rbe if rbe is not None else 1.0) * (rba if rba is not None else 1.0)
            flag = "   <-- INCONSISTENT" if abs(prod - rew) > EPS else ""
            print(f"   basis={'+'.join(b[:3] for b in basis) or '-':8} "
                  f"rbENV={rbe} allenv={alle} rbACT={rba} allact={alla} "
                  f"reward={rew}  x{k}{flag}")

    rule(3, "TRAJECTORY-LEVEL STATISTICS (independent of any reward field)")
    print("These come from the message log and assertion lists only. If two\n"
          "runs of a file agree here, the agent behaved identically.\n")
    print(f'{"condition":20}{"n_env":>7}{"env_met":>9}{"n_act":>7}{"act_ok":>9}'
          f'{"xfer":>8}{"toolerr":>9}{"msgs":>8}{"prompt_tok":>12}')
    for c in ORDER:
        env = [e["met"] for s in sims[c] for e in (s["reward_info"].get("env_assertions") or [])]
        act = [a["action_match"] for s in sims[c] for a in (s["reward_info"].get("action_checks") or [])]
        xf = [made_transfer(s) for s in sims[c]]
        te = [sum(1 for m in s["messages"] if m.get("role") == "tool" and m.get("error")) for s in sims[c]]
        ms = [len(s["messages"]) for s in sims[c]]
        pt = []
        for s in sims[c]:
            u = [m["usage"]["prompt_tokens"] for m in s["messages"]
                 if m.get("role") == "assistant" and m.get("usage")]
            if u:
                pt.append(sum(u) / len(u))
        print(f"{c:20}{len(env):7d}{sum(env)/len(env):9.4f}{len(act):7d}"
              f"{sum(act)/len(act):9.4f}{sum(xf)/len(xf):8.4f}"
              f"{sum(te)/len(te):9.4f}{sum(ms)/len(ms):8.2f}"
              f"{sum(pt)/len(pt):12.4f}")

    rule(4, "STRICT REWARD SPLIT BY REWARD BASIS")
    print("The ENV+ACTION tasks are the ones whose gold action is a transfer.\n")
    print(f'{"condition":20}{"ENV only":>12}{"n":>5}{"ENV+ACTION":>13}{"n":>5}'
          f'{"xfer match":>12}')
    for c in ORDER:
        g = collections.defaultdict(list)
        need = got = 0
        for s in sims[c]:
            ri = s["reward_info"]
            b = tuple(ri.get("reward_basis") or ())
            key = "env" if b == ("ENV_ASSERTION",) else ("both" if len(b) == 2 else "none")
            g[key].append(strict_reward(ri)[0])
            xf = [a for a in (ri.get("action_checks") or [])
                  if a["action"]["name"] == "transfer_to_human_agents"]
            if xf:
                need += 1
                got += all(a["action_match"] for a in xf)
        e, bo = g["env"], g["both"]
        print(f"{c:20}{sum(e)/len(e):12.4f}{len(e):5d}"
              f"{sum(bo)/len(bo):13.4f}{len(bo):5d}{f'{got}/{need}':>12}")

    rule(5, "SENSITIVITY: how unscored simulations are handled")
    print("Only affects conditions with early terminations. Both columns are\n"
          "shown so the choice can be seen not to drive the ranking.\n")
    print(f'{"condition":20}{"unscored":>10}{"as 0.0":>9}{"excluded":>10}')
    for c in ORDER:
        vals = [strict_reward(s["reward_info"]) for s in sims[c]]
        zeroed = [v for v, _ in vals]
        kept = [v for v, ok in vals if ok]
        n_un = sum(1 for _, ok in vals if not ok)
        print(f"{c:20}{n_un:10d}{sum(zeroed)/len(zeroed):9.4f}"
              f"{sum(kept)/len(kept):10.4f}")


if __name__ == "__main__":
    main()
