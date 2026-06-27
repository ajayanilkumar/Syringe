"""End-to-end Syringe example on Gemini.

Requires:  GEMINI_API_KEY (or GOOGLE_API_KEY) in the environment
           pip install -r requirements.txt   (google-genai, pandas)

Run:       python examples/gemini_data_analytics.py
"""
import os

import pandas as pd

from syringe import Syringe, SyringeConfig, DataAnalyticsProtocol, ToolCallRecord
from syringe.embeddings import GeminiEmbeddingModel, HashingEmbeddingModel
from syringe.llm import GeminiLLM, ExtractiveLLM


def build_syringe() -> Syringe:
    if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
        embedding_model = GeminiEmbeddingModel(model="gemini-embedding-001")
        llm = GeminiLLM(model="gemini-2.5-flash")
        config = SyringeConfig(context_budget=8000, generate_summaries=True)
        print(">> Using Gemini (gemini-2.5-flash + gemini-embedding-001)")
    else:
        embedding_model = HashingEmbeddingModel()
        llm = ExtractiveLLM()
        config = SyringeConfig(context_budget=8000, generate_summaries=False,
                               cluster_threshold=0.35)
        print(">> No GEMINI_API_KEY found — falling back to offline embedder/summaries")

    return Syringe(
        protocol=DataAnalyticsProtocol(),
        embedding_model=embedding_model,
        llm=llm,
        config=config,
    )


def main():
    sg = build_syringe()

    sales = pd.DataFrame({
        "region": ["West", "East", "North", "South", "Central"] * 100,
        "revenue": list(range(500)),
        "quantity": list(range(500)),
    })
    top5 = pd.DataFrame({
        "region": ["West", "East", "North", "South", "Central"],
        "revenue": [2_100_000, 1_890_000, 1_500_000, 1_200_000, 900_000],
    })
    churn = pd.DataFrame({"customer": range(800), "churn": [0, 1] * 400})

    sg.inject(
        user_query="Load the Q3 sales revenue by region from the warehouse",
        tool_calls=[ToolCallRecord("sql_executor", {"query": "SELECT * FROM sales WHERE quarter='Q3'"}, "")],
        agent_response="Loaded 500 sales records.",
        tool_outputs=[sales],
    )
    sg.inject(
        user_query="Show me the top 5 sales regions by revenue",
        tool_calls=[ToolCallRecord("pandas_transform", {"operation": "groupby"}, "")],
        agent_response="Top 5: West $2.1M, East $1.9M...",
        tool_outputs=[top5],
    )
    sg.inject(
        user_query="Now load the customer churn dataset",
        tool_calls=[ToolCallRecord("sql_executor", {"query": "SELECT * FROM customer_churn"}, "")],
        agent_response="Loaded 800 customer records.",
        tool_outputs=[churn],
    )

    # The critical elliptical-reference turn.
    query = "Compare the churn rates with the regional revenue from earlier"
    dose = sg.draw(query)

    print("\n=== Session overview ===")
    print(sg.get_session_overview())
    print(f"\n=== Assembled Dose ({dose.total_tokens} tokens) ===")
    print(dose.to_string())
    print(f"\nReferenced artifacts: {dose.referenced_artifact_ids}")


if __name__ == "__main__":
    main()
