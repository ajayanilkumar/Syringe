"""CORAL (NAACL 2025) conversational-retrieval spike — recall@k vs conditions.

At each gold-annotated turn, each condition forms a retrieval query from the
conversation so far; a FIXED BM25 retriever searches the 200K-passage corpus;
recall@k / MRR are scored against the benchmark's gold passage ids.

Interleaved mode (--group-size N > 1) weaves N source conversations into one
session round-robin — the interference regime where recent-window context is
actively wrong and memory has to recover the turn's own thread.

Smoke test:
    python scripts/run_coral.py --sessions 3 --group-size 4 \
        --conditions raw,recent_window,full_history,gold_rewrite
    # syringe condition needs OPENAI_API_KEY (embeddings + cascade tiers):
    python scripts/run_coral.py --sessions 2 --group-size 4 \
        --conditions recent_window,syringe --observe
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/coral")
    ap.add_argument("--sessions", type=int, default=3,
                    help="number of (interleaved) sessions to run")
    ap.add_argument("--group-size", type=int, default=4,
                    help="source conversations woven per session (1 = native)")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--budget", type=int, default=2000)
    ap.add_argument("--conditions",
                    default="raw,recent_window,full_history,gold_rewrite,syringe")
    ap.add_argument("--observe", action="store_true",
                    help="capture Syringe internals into the observability store")
    ap.add_argument("--out", default="results/coral_spike.json")
    args = ap.parse_args()

    if args.observe:
        os.environ["SYRINGE_OBSERVE"] = "1"

    from syringe.eval.coral import load_coral, interleave_sessions
    from syringe.eval.coral.loader import load_corpus
    from syringe.eval.coral.runner import (
        BM25Index, FullHistory, GoldRewrite, RawQuestion, RecentWindow,
        SyringeQuery, run_condition)

    print("loading conversations...")
    base = load_coral(args.data_dir)
    if args.group_size > 1:
        sessions = interleave_sessions(base, group_size=args.group_size,
                                       seed=args.seed)
    else:
        sessions = base
    sessions = sessions[: args.sessions]
    n_turns = sum(len(s.turns) for s in sessions)
    n_gold = sum(1 for s in sessions for t in s.turns if t.gold_pids)
    print(f"CORAL: {len(sessions)} sessions x group {args.group_size} | "
          f"{n_turns} turns, {n_gold} gold-scored\n")

    print("loading corpus + building BM25 index (~200K passages)...")
    t0 = time.time()
    cache = os.path.join(args.data_dir, "bm25_index.pkl")
    index = BM25Index(load_corpus(args.data_dir), cache_path=cache)
    print(f"  index ready in {time.time() - t0:.0f}s\n")

    conditions = {}
    for name in [c.strip() for c in args.conditions.split(",")]:
        if name == "raw":
            conditions[name] = RawQuestion()
        elif name == "recent_window":
            conditions[name] = RecentWindow(k=3)
        elif name == "full_history":
            conditions[name] = FullHistory()
        elif name == "gold_rewrite":
            conditions[name] = GoldRewrite()
        elif name in ("syringe", "syringe_no_entities"):
            from syringe import SyringeConfig
            from syringe.embeddings import OpenAIEmbeddingModel
            from syringe.llm import make_tier_llms
            from syringe.core.config import apply_env_ablation
            cfg = apply_env_ablation(
                SyringeConfig(context_budget=args.budget,
                              generate_summaries=True, cluster_threshold=0.55))
            summary_llm, reasoning_llm = make_tier_llms(cfg)
            conditions[name] = SyringeQuery(
                OpenAIEmbeddingModel(), cfg, summary_llm=summary_llm,
                reasoning_llm=reasoning_llm,
                observe_label=f"coral · {name}",
                use_entities=(name == "syringe"))
        else:
            raise SystemExit(f"unknown condition: {name}")

    results = []
    for name, ctx in conditions.items():
        print(f"=== condition: {name} ===")
        res = run_condition(name, ctx, sessions, index)
        results.append(res)
        print(f"  {res}\n")

    print("=" * 72)
    for r in results:
        print(r)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump([{
            "condition": r.condition, "n_scored": r.n_scored,
            "recall": r.recall, "mrr": r.mrr, "details": r.details,
        } for r in results], f, indent=1)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
