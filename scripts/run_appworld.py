"""Smoke-test / eval Syringe on AppWorld with Gemini.

Compares context-management conditions on Task Goal Completion (TGC):
  - full_history : concatenate every prior (code, output) step (baseline)
  - syringe      : Syringe assembles a budget-bounded Dose

Setup (one time):
    pip install appworld && appworld install && appworld download data
    export GOOGLE_API_KEY=...   (or put it in .env)

Run a quick smoke test (3 tasks):
    python examples/run_appworld.py --tasks 3

Full test-normal split:
    python examples/run_appworld.py --split test_normal --tasks 168
"""
import argparse
import json
import os
import time

try:
    from dotenv import load_dotenv, find_dotenv
    load_dotenv(find_dotenv(usecwd=True))
except ModuleNotFoundError:
    pass

from syringe import SyringeConfig
from syringe.eval.appworld import FullHistoryContext, SyringeContext
from syringe.eval.appworld.runner import run_tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--tasks", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=20)
    ap.add_argument("--budget", type=int, default=16000,
                    help="context budget (tokens). Tool-calling agents need a "
                         "production-realistic budget; 6000 starved the dose.")
    ap.add_argument("--model", default=None,
                    help="agent model override; default = provider's agent model")
    ap.add_argument("--conditions", default="full_history,syringe")
    ap.add_argument("--server-url", default="http://localhost:8123",
                    help="AppWorld environment server (run in the appworld venv: "
                         "appworld serve environment --port 8123)")
    ap.add_argument("--observe", action="store_true",
                    help="capture Syringe internals into the observability store")
    ap.add_argument("--out-dir", default="results",
                    help="where to persist the recorded conversation per condition "
                         "(results/appworld_{cond}_{split}.json)")
    args = ap.parse_args()

    if args.observe:
        os.environ["SYRINGE_OBSERVE"] = "1"

    from syringe.eval.appworld.client import remote_task_ids
    task_ids = remote_task_ids(split=args.split)[: args.tasks]
    print(f"AppWorld {args.split}: {len(task_ids)} tasks | budget {args.budget}\n")

    from syringe.embeddings import OpenAIEmbeddingModel
    embed = OpenAIEmbeddingModel()
    from syringe.core.config import apply_env_ablation
    syringe_config = apply_env_ablation(
        SyringeConfig(context_budget=args.budget,
                      generate_summaries=True,
                      cluster_threshold=0.55))
    # All LLMs via the provider registry — one knob (SYRINGE_LLM_PROVIDER /
    # config.llm_provider, OpenAI by default) switches agent + cascade tiers.
    # --model overrides just the agent model.
    from syringe.llm import make_agent_llm, make_tier_llms
    llm = make_agent_llm(syringe_config, model=args.model)   # code generation (agent side)
    summary_llm, reasoning_llm = make_tier_llms(syringe_config)

    factories = {
        "full_history": lambda: FullHistoryContext(),
        "syringe": lambda: SyringeContext(embed, syringe_config, llm,
                                          summary_llm=summary_llm,
                                          reasoning_llm=reasoning_llm,
                                          observe_label=f"appworld · {args.split}"),
    }

    results = []
    conds = [c.strip() for c in args.conditions.split(",")]
    for cond in conds:
        print(f"=== condition: {cond} ===")
        res = run_tasks(task_ids, llm, factories[cond],
                        experiment_name=f"syringe_{cond}", max_steps=args.max_steps,
                        server_url=args.server_url)
        results.append(res)
        print()

    print(f"{'condition':>14} | {'TGC':>5} | {'SGC':>5} | {'steps':>5} | {'prompt_toks':>11}")
    print("-" * 56)
    for r in results:
        print(r)

    # AAAI ledger: one auditable row per condition (metrics + code identity),
    # plus a standalone transcript file with the recorded conversation. The
    # ledger row carries the captured observability session_ids so a reviewer
    # can drill: results table -> eval_runs row -> per-turn sessions -> transcript.
    from statistics import mean as _mean
    from syringe.observability.evallog import log_eval_run, _git_commit
    os.makedirs(args.out_dir, exist_ok=True)
    for cond, r in zip(conds, results):
        rates = [t for t in r.test_pass_rate if t == t]  # drop NaN
        metrics = {"TGC": r.task_goal_completion,
                   "SGC": r.scenario_goal_completion,
                   "avg_test_pass_rate": _mean(rates) if rates else float("nan"),
                   "avg_steps": r.avg_steps,
                   "avg_prompt_tokens": r.mean_prompt_tokens,
                   "summary": str(r)}
        params = {"tasks": args.tasks, "budget": args.budget,
                  "max_steps": args.max_steps,
                  "ablation": os.getenv("SYRINGE_ABLATION")}
        models = {"agent": args.model or "provider-default"}
        run_id = log_eval_run(
            benchmark="appworld", condition=cond, split=args.split,
            params=params, models=models, metrics=metrics,
            session_ids=r.session_ids, paper_table="T1")

        out_path = os.path.join(args.out_dir,
                                f"appworld_{cond}_{args.split}.json")
        with open(out_path, "w") as f:
            json.dump({
                "benchmark": "appworld", "condition": cond, "split": args.split,
                "run_id": run_id, "git_commit": _git_commit(),
                "created_at": time.time(),
                "params": params, "models": models, "metrics": metrics,
                "session_ids": r.session_ids,
                "tasks": r.transcripts,
            }, f, indent=1, default=str)
        print(f"wrote transcript -> {out_path}  (run_id={run_id}, "
              f"{len(r.transcripts)} tasks)")


if __name__ == "__main__":
    main()
