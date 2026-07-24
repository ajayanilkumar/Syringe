"""Syringe — hierarchical graph-structured session memory for tool-augmented LLM agents.

Quick start (OpenAI is the default cascade provider)::

    from syringe import Syringe, SyringeConfig, DataAnalyticsProtocol, ToolCallRecord
    from syringe.embeddings import GeminiEmbeddingModel
    from syringe.llm import make_summary_llm, make_reasoning_llm

    # Two-tier cascade: gpt-5.4-nano (summaries) + gpt-5.4-mini (reasoning) by
    # default; override via SyringeConfig / SYRINGE_LLM_PROVIDER env.
    sg = Syringe(
        protocol=DataAnalyticsProtocol(),
        embedding_model=GeminiEmbeddingModel(),       # gemini-embedding-001
        summary_llm=make_summary_llm(),
        reasoning_llm=make_reasoning_llm(),
        config=SyringeConfig(context_budget=8000),
    )

    dose = sg.draw(user_query="Compare churn with revenue from earlier")
    prompt = f"{dose.to_string()}\n\nUser: ...\nAssistant:"

    sg.inject(user_query=..., tool_calls=[...], agent_response=..., tool_outputs=[...])
"""
from .core.config import SyringeConfig
from .core.edges import Edge, EdgeType
from .core.graph import Syringe
from .core.types import (
    ArtifactNode,
    ArtifactType,
    Dose,
    Reference,
    ToolCallRecord,
    TopicCluster,
    TurnNode,
)
from .protocols import (
    DataAnalyticsProtocol,
    Protocol,
    ResearchProtocol,
    SoftwareEngineeringProtocol,
    SQLProtocol,
)

__version__ = "0.1.0"

__all__ = [
    "Syringe",
    "SyringeConfig",
    "Dose",
    "ArtifactNode",
    "ArtifactType",
    "ToolCallRecord",
    "TurnNode",
    "TopicCluster",
    "Reference",
    "Edge",
    "EdgeType",
    "Protocol",
    "DataAnalyticsProtocol",
    "SoftwareEngineeringProtocol",
    "ResearchProtocol",
    "SQLProtocol",
]
