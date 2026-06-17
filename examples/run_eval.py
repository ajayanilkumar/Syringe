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
    build_ablation_strategies,
    evaluate,
    scaling_curve,
    sweep_budget_allocation,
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

    # --- Ablation study (paper Table 2) ---
    print("\nAblation study (each row removes one component):")
    print(f"{'variant':>24} | {'recall':>6} | {'tgt_prec':>8} | {'art_recall':>10}")
    print("-" * 60)
    for strat in build_ablation_strategies(DataAnalyticsProtocol, embed, config):
        m = evaluate(strat, sessions).metrics
        print(f"{strat.name:>24} | {m['context_recall']:.3f} | "
              f"{m.get('targeted_precision', float('nan')):.3f}    | "
              f"{m['artifact_recall']:.3f}")

    # --- Budget-allocation sweep (paper C4) ---
    print("\nBudget-allocation sweep (sorted by recall, then targeted precision):")
    print(f"{'allocation':>22} | {'recall':>6} | {'tgt_prec':>8}")
    print("-" * 44)
    for name, m in sweep_budget_allocation(DataAnalyticsProtocol, embed, config, sessions):
        print(f"{name:>22} | {m['context_recall']:.3f} | {m.get('targeted_precision', float('nan')):.3f}")

    # --- Scaling curve (recall vs turn position) ---
    print("\nScaling: context recall by turn position")
    curve = scaling_curve(lambda: SyringeStrategy(DataAnalyticsProtocol(), embed, config), sessions)
    for b, r in zip(curve["bins"], curve["recall"]):
        print(f"  turns {b:>7}: {r:.3f}")


if __name__ == "__main__":
    main()
