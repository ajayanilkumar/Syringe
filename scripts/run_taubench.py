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
from syringe.eval.taubench import (FullHistoryTauContext, RecentHistoryTauContext,
                                   LangMemTauContext, ReSumTauContext,
                                   LlamaIndexTauContext, Mem0TauContext,
                                   SyringeTauContext)
from syringe.eval.taubench.runner import run_tau_tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="retail", choices=["retail", "airline"])
    ap.add_argument("--tasks", type=int, default=2)
    ap.add_argument("--split", default="test")
    ap.add_argument("--max-steps", type=int, default=20)
    ap.add_argument("--budget", type=int, default=16000,
                    help="context budget (tokens). Tool-calling agents need a "
                         "production-realistic budget; 4000 starved the dose.")
    ap.add_argument("--agent-model", default="gpt-5.4-mini")
    ap.add_argument("--agent-provider", default="openai",
                    help="litellm provider for the agent (openai|gemini|anthropic).")
    ap.add_argument("--user-model", default="gpt-5.4-mini",
                    help="User simulator stays fixed (cheaper) so the agent "
                         "comparison is clean.")
    ap.add_argument("--user-provider", default="openai")
    ap.add_argument("--conditions", default="full_history,syringe",
                    help="comma list: full_history,recent_history,resum,langmem,"
                         "llamaindex,mem0,syringe,syringe_no_recency")
    ap.add_argument("--observe", action="store_true",
                    help="capture Syringe internals into the observability store")
    args = ap.parse_args()

    if args.observe:
        os.environ["SYRINGE_OBSERVE"] = "1"

    task_indices = list(range(args.tasks))
    print(f"tau-bench {args.env}/{args.split}: {len(task_indices)} tasks | "
          f"agent {args.agent_model} | user {args.user_model} | budget {args.budget}\n")

    # OpenAI embeddings (avoids the Gemini free-tier wall; matches the OpenAI run).
    from syringe.embeddings import OpenAIEmbeddingModel
    embed = OpenAIEmbeddingModel()
    from syringe.core.config import apply_env_ablation
    syringe_config = apply_env_ablation(
        SyringeConfig(context_budget=args.budget,
                      generate_summaries=True, cluster_threshold=0.55))
    # v3 two-tier cascade LLMs — provider from config/env (OpenAI by default:
    # gpt-5.4-nano summaries / gpt-5.4-mini reasoning).
    from syringe.llm import make_tier_llms
    summary_llm, reasoning_llm = make_tier_llms(syringe_config)
    # Framework baselines run their own internal LLM — match it to the run's
    # provider (gpt-* names dispatch to OpenAI inside memory_baselines).
    baseline_model = ("gpt-5.4-nano" if args.agent_provider == "openai"
                      else "gemini-3.1-flash-lite")
    factories = {
        "full_history": lambda: FullHistoryTauContext(),
        "recent_history": lambda: RecentHistoryTauContext(budget_tokens=args.budget),
        "resum": lambda: ReSumTauContext(summary_llm),
        "langmem": lambda: LangMemTauContext(model_name=baseline_model),
        "llamaindex": lambda: LlamaIndexTauContext(llm_model=baseline_model),
        "mem0": lambda: Mem0TauContext(llm_model=baseline_model),
        "syringe": lambda: SyringeTauContext(embed, syringe_config,
                                             summary_llm=summary_llm,
                                             reasoning_llm=reasoning_llm,
                                             observe_label=f"taubench · {args.env}"),
        # Ablation: full compression, no verbatim recency window.
        "syringe_no_recency": lambda: SyringeTauContext(
            embed, syringe_config, recent_token_budget=0,
            summary_llm=summary_llm, reasoning_llm=reasoning_llm),
    }

    results = []
    for cond in args.conditions.split(","):
        cond = cond.strip()
        print(f"=== condition: {cond} ===")
        res = run_tau_tasks(
            args.env, task_indices,
            agent_model=args.agent_model, agent_provider=args.agent_provider,
            context_manager_factory=factories[cond],
            user_model=args.user_model, user_provider=args.user_provider,
            task_split=args.split, max_steps=args.max_steps)
        results.append(res)
        print()

    print(f"{'condition':>14} | {'pass@1':>6} | {'reward':>6} | {'steps':>5} | {'prompt_toks':>11}")
    print("-" * 60)
    for r in results:
        print(r)


if __name__ == "__main__":
    main()
