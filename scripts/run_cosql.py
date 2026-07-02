"""Evaluate Syringe on CoSQL (conversational text-to-SQL) with Gemini.

Native CoSQL (short) and/or CoSQL-Long (augmented, long sessions), scored by
execution accuracy against CoSQL's SQLite DBs.

Setup:
    export COSQL_DIR=/path/to/cosql_dataset
    export GOOGLE_API_KEY=...        (or .env)

    python examples/run_cosql.py --mode native --tasks 10
    python examples/run_cosql.py --mode long   --tasks 10
"""
import argparse
import os

try:
    from dotenv import load_dotenv, find_dotenv
    load_dotenv(find_dotenv(usecwd=True))
except ModuleNotFoundError:
    pass
if os.getenv("GOOGLE_API_KEY") and not os.getenv("GEMINI_API_KEY"):
    os.environ["GEMINI_API_KEY"] = os.environ["GOOGLE_API_KEY"]

from syringe import SyringeConfig
from syringe.embeddings import GeminiEmbeddingModel
from syringe.eval import JSONLCheckpoint
from syringe.eval.cosql import load_dialogues, build_cosql_long
from syringe.eval.cosql.agent import (FullHistoryCoSQLContext,
                                      SlidingWindowCoSQLContext, SyringeCoSQLContext)
from syringe.eval.cosql.runner import run_cosql_checkpointed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["native", "long"], default="native")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--tasks", type=int, default=10)
    ap.add_argument("--budget", type=int, default=3000)
    ap.add_argument("--model", default=None,
                    help="agent model override; default = provider's agent model")
    ap.add_argument("--cosql-dir", default=os.getenv("COSQL_DIR"))
    args = ap.parse_args()

    if not args.cosql_dir:
        raise SystemExit("Set COSQL_DIR or pass --cosql-dir to the cosql_dataset directory.")

    cfg_provider = SyringeConfig()
    from syringe.llm import make_agent_llm
    llm = make_agent_llm(cfg_provider, model=args.model)   # provider from config/env
    embed = GeminiEmbeddingModel()
    cfg = SyringeConfig(context_budget=args.budget, generate_summaries=False,
                        cluster_threshold=0.5)
    conditions = {
        "full_history": lambda: FullHistoryCoSQLContext(),
        "sliding_window_k3": lambda: SlidingWindowCoSQLContext(k=3),
        "syringe": lambda: SyringeCoSQLContext(embed, cfg, llm),
    }

    if args.mode == "native":
        dialogues = load_dialogues(args.split, cosql=args.cosql_dir, limit=args.tasks)
    else:
        dialogues = build_cosql_long(load_dialogues(args.split, cosql=args.cosql_dir),
                                     dialogues_per_session=3, callbacks_per_session=2,
                                     max_sessions=args.tasks, seed=0)
    avg_turns = sum(len(d.turns) for d in dialogues) / max(1, len(dialogues))
    print(f"CoSQL {args.mode}: {len(dialogues)} sessions, avg {avg_turns:.1f} turns | "
          f"model {args.model}\n")

    os.makedirs("results", exist_ok=True)
    ckpt = JSONLCheckpoint(f"results/cosql_{args.mode}_{args.model}.jsonl")
    run_cosql_checkpointed(ckpt, conditions, dialogues, llm, cosql_dir=args.cosql_dir)

    print("\n=== summary ===")
    for cond, m in ckpt.summary().items():
        print(f"{cond:>20}: exec_acc={m['avg_reward']:.3f}  "
              f"tokens/turn={m['avg_prompt_tokens']:.0f}  n={m['n']}")


if __name__ == "__main__":
    main()
