"""Run the Syringe eval harness on a synthetic ToolTurnBench.

Generates a benchmark, evaluates Syringe vs baselines, prints a results table.
Uses Gemini embeddings if GEMINI_API_KEY/GOOGLE_API_KEY is set (loaded from
.env), else the offline hashing embedder.

    python examples/run_eval.py
"""
import os

try:
    from dotenv import load_dotenv, find_dotenv
    load_dotenv(find_dotenv(usecwd=True))
except ModuleNotFoundError:
    pass

from syringe import SyringeConfig, DataAnalyticsProtocol
from syringe.embeddings import GeminiEmbeddingModel, HashingEmbeddingModel
from syringe.eval import (
    FullContextStrategy,
    SlidingWindowStrategy,
    SyringeStrategy,
    WindowSummaryStrategy,
    evaluate,
)
from syringe.eval.generate import generate_benchmark


def build_embedding_model():
    if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
        print("Embeddings: Gemini gemini-embedding-001\n")
        return GeminiEmbeddingModel(), 0.65
    print("Embeddings: offline hashing (set GEMINI_API_KEY for semantic quality)\n")
    return HashingEmbeddingModel(dim=512), 0.30


def main():
    sessions = generate_benchmark(n_sessions=8, target_turns=24, seed=0)
    n_annotated = sum(len(s.annotated_turns()) for s in sessions)
    print(f"Benchmark: {len(sessions)} sessions, {n_annotated} annotated turns\n")

    embed, cluster_threshold = build_embedding_model()
    config = SyringeConfig(context_budget=8000, generate_summaries=False,
                           cluster_threshold=cluster_threshold)

    strategies = [
        FullContextStrategy(),
        SlidingWindowStrategy(k=5),
        WindowSummaryStrategy(k=5),
        SyringeStrategy(DataAnalyticsProtocol(), embed, config),
    ]

    results = [evaluate(s, sessions) for s in strategies]

    print(f"{'strategy':>22} | {'recall':>6} | {'prec':>5} | {'tokens':>7} | time")
    print("-" * 64)
    for r in results:
        print(r)

    print("\nRecall by difficulty (hard = 10+ turns back):")
    print(f"{'strategy':>22} | {'easy':>5} | {'medium':>6} | {'hard':>5}")
    print("-" * 50)
    for r in results:
        m = r.metrics
        print(f"{r.strategy:>22} | {m.get('recall_easy', float('nan')):.3f} | "
              f"{m.get('recall_medium', float('nan')):.3f}  | "
              f"{m.get('recall_hard', float('nan')):.3f}")


if __name__ == "__main__":
    main()
