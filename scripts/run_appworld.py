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
import os

try:
    from dotenv import load_dotenv, find_dotenv
    load_dotenv(find_dotenv(usecwd=True))
except ModuleNotFoundError:
    pass

from syringe import SyringeConfig
from syringe.embeddings import GeminiEmbeddingModel
from syringe.llm import GeminiLLM
from syringe.eval.appworld import FullHistoryContext, SyringeContext
from syringe.eval.appworld.runner import run_tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--tasks", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=20)
    ap.add_argument("--budget", type=int, default=6000)
    ap.add_argument("--model", default="gemini-3.5-flash")
    ap.add_argument("--conditions", default="full_history,syringe")
    ap.add_argument("--server-url", default="http://localhost:8123",
                    help="AppWorld environment server (run in the appworld venv: "
                         "appworld serve environment --port 8123)")
    args = ap.parse_args()

    if not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):
        raise SystemExit("Set GOOGLE_API_KEY / GEMINI_API_KEY (AppWorld agent needs Gemini).")

    from syringe.eval.appworld.client import remote_task_ids
    task_ids = remote_task_ids(split=args.split)[: args.tasks]
    print(f"AppWorld {args.split}: {len(task_ids)} tasks | model {args.model} "
          f"| budget {args.budget}\n")

    llm = GeminiLLM(model=args.model)               # code generation
    embed = GeminiEmbeddingModel()
    # v3 two-tier cascade: light for summaries/gate/routing, heavier for
    # selection/fragmenting. generate_summaries=True so the router routes on
    # real summaries (recall-first).
    summary_llm = GeminiLLM(model="gemini-3.1-flash-lite")
    reasoning_llm = GeminiLLM(model="gemini-3.5-flash")
    syringe_config = SyringeConfig(context_budget=args.budget,
                                   generate_summaries=True,
                                   cluster_threshold=0.55)

    factories = {
        "full_history": lambda: FullHistoryContext(),
        "syringe": lambda: SyringeContext(embed, syringe_config, llm,
                                          summary_llm=summary_llm,
                                          reasoning_llm=reasoning_llm),
    }

    results = []
    for cond in args.conditions.split(","):
        cond = cond.strip()
        print(f"=== condition: {cond} ===")
        res = run_tasks(task_ids, llm, factories[cond],
                        experiment_name=f"syringe_{cond}", max_steps=args.max_steps,
                        server_url=args.server_url)
        results.append(res)
        print()

    print(f"{'condition':>14} | {'TGC':>5} | {'steps':>5} | {'prompt_toks':>11}")
    print("-" * 48)
    for r in results:
        print(r)


if __name__ == "__main__":
    main()
