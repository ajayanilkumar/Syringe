"""Evaluate Syringe on tau-bench (retail/airline) with Gemini.

Compares context-management conditions on pass@1 (task success):
  - full_history : full growing message list (the tau-bench baseline)
  - syringe      : system wiki + a Syringe-assembled, budget-bounded context

Setup:
    pip install "git+https://github.com/sierra-research/tau-bench.git"
    export GOOGLE_API_KEY=...   (or .env)  -- used for agent AND user simulator

Smoke test (2 tasks):
    python examples/run_taubench.py --env retail --tasks 2

Both the agent and the user simulator run on Gemini via litellm.
"""
import argparse
import os

try:
    from dotenv import load_dotenv, find_dotenv
    load_dotenv(find_dotenv(usecwd=True))
except ModuleNotFoundError:
    pass

# litellm's Gemini provider reads GEMINI_API_KEY.
if os.getenv("GOOGLE_API_KEY") and not os.getenv("GEMINI_API_KEY"):
    os.environ["GEMINI_API_KEY"] = os.environ["GOOGLE_API_KEY"]

from syringe import SyringeConfig
from syringe.embeddings import GeminiEmbeddingModel
from syringe.eval.taubench import FullHistoryTauContext, SyringeTauContext
from syringe.eval.taubench.runner import run_tau_tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="retail", choices=["retail", "airline"])
    ap.add_argument("--tasks", type=int, default=2)
    ap.add_argument("--split", default="test")
    ap.add_argument("--max-steps", type=int, default=20)
    ap.add_argument("--budget", type=int, default=4000)
    ap.add_argument("--agent-model", default="gemini-3.5-flash")
    ap.add_argument("--user-model", default="gemini-2.5-flash",
                    help="User simulator stays fixed (cheaper) so the agent "
                         "comparison is clean.")
    ap.add_argument("--conditions", default="full_history,syringe")
    args = ap.parse_args()

    if not os.getenv("GEMINI_API_KEY"):
        raise SystemExit("Set GOOGLE_API_KEY / GEMINI_API_KEY.")

    task_indices = list(range(args.tasks))
    print(f"tau-bench {args.env}/{args.split}: {len(task_indices)} tasks | "
          f"agent {args.agent_model} | user {args.user_model} | budget {args.budget}\n")

    embed = GeminiEmbeddingModel()
    syringe_config = SyringeConfig(context_budget=args.budget,
                                   generate_summaries=False, cluster_threshold=0.55)
    factories = {
        "full_history": lambda: FullHistoryTauContext(),
        "syringe": lambda: SyringeTauContext(embed, syringe_config),
        # Ablation: full compression, no verbatim recency window. Expected to
        # hurt the native tool-calling agent -> motivates the hybrid design.
        "syringe_no_recency": lambda: SyringeTauContext(
            embed, syringe_config, recent_token_budget=0),
    }

    results = []
    for cond in args.conditions.split(","):
        cond = cond.strip()
        print(f"=== condition: {cond} ===")
        res = run_tau_tasks(
            args.env, task_indices,
            agent_model=args.agent_model, agent_provider="gemini",
            context_manager_factory=factories[cond],
            user_model=args.user_model, user_provider="gemini",
            task_split=args.split, max_steps=args.max_steps)
        results.append(res)
        print()

    print(f"{'condition':>14} | {'pass@1':>6} | {'reward':>6} | {'steps':>5} | {'prompt_toks':>11}")
    print("-" * 60)
    for r in results:
        print(r)


if __name__ == "__main__":
    main()
