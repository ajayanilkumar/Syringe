# Syringe

Precision context injection for tool-augmented LLM agents. Syringe tracks your
session's tools, artifacts, and topics in a three-tier graph, then **draws**
exactly the context your next turn needs — within a fixed token budget.

## Why

Tool-using agents (SQL, pandas, code interpreters, retrievers) produce
*structured artifacts* across long sessions. Sliding windows drop them,
summarization loses the actual data, and keeping everything blows the context
window. Syringe keeps full artifacts in storage, summaries as the default
representation, and assembles the right slice on demand.

Three tiers:

- **Tier 1 — Topic clusters:** semantic clusters of turns with rolling summaries (`TopicCluster`)
- **Tier 2 — Turn nodes:** user query + tool calls + summary (`TurnNode`)
- **Tier 3 — Artifact nodes:** raw tool outputs with schema + compact repr (`ArtifactNode`)

## Install

```bash
uv venv .venv
VIRTUAL_ENV=.venv uv pip install -r requirements.txt -e .
```

`requirements.txt` pulls in the Gemini provider (`google-genai`), `pandas`,
`tiktoken`, and `pytest`. The core library only needs `numpy`; everything else
is optional and imported lazily.

## Quick start (Gemini)

```python
from syringe import Syringe, SyringeConfig, DataAnalyticsProtocol, ToolCallRecord
from syringe.embeddings import GeminiEmbeddingModel
from syringe.llm import GeminiLLM

sg = Syringe(
    protocol=DataAnalyticsProtocol(),
    embedding_model=GeminiEmbeddingModel(),        # gemini-embedding-001
    llm=GeminiLLM("gemini-2.5-flash"),             # or gemini-2.5-pro
    config=SyringeConfig(context_budget=8000),
)

# BEFORE a turn: draw context
dose = sg.draw(user_query="Compare churn with revenue from earlier")
prompt = f"{dose.to_string()}\n\nUser: ...\nAssistant:"

# AFTER a turn: inject the completed turn
sg.inject(
    user_query="Compare churn with revenue from earlier",
    tool_calls=[ToolCallRecord("pandas_transform", {"operation": "merge"}, "merged 12 rows")],
    agent_response="Here's the comparison...",
    tool_outputs=[merged_dataframe],
)
```

Set `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) in your environment.

The signature methods are **`draw()`** (assemble context → returns a `Dose`) and
**`inject()`** (ingest a turn). `dose.to_string()` renders the prompt section.

## Modularity & providers

Providers are pluggable behind small interfaces. Gemini is first-class; OpenAI
and Anthropic ship too, and an offline `HashingEmbeddingModel` + `ExtractiveLLM`
let you run with **no API key** (used by the test suite and the example fallback).

| Role | Interface | Implementations |
|------|-----------|-----------------|
| Embeddings | `syringe.embeddings.EmbeddingModel` | `GeminiEmbeddingModel`, `OpenAIEmbeddingModel`, `SentenceTransformerEmbeddingModel`, `HashingEmbeddingModel` |
| Summaries  | `syringe.llm.LLMInterface`       | `GeminiLLM`, `OpenAILLM`, `AnthropicLLM`, `ExtractiveLLM` |
| Domain     | `syringe.Protocol`               | `DataAnalyticsProtocol`, `SoftwareEngineeringProtocol`, `ResearchProtocol` |

Implement a `Protocol` to support a new domain — the graph, clustering,
reference detection, and assembly are domain-agnostic.

## Run the example & tests

```bash
.venv/bin/python examples/gemini_data_analytics.py   # falls back offline w/o a key
.venv/bin/python -m pytest -q
```

## Public API

- `Syringe.draw(user_query) -> Dose`
- `Syringe.inject(user_query, tool_calls, agent_response, tool_outputs) -> TurnNode`
- `get_session_overview()`, `get_turn(id)`, `get_artifact(id)`, `get_lineage(id)`
- `export_graph()` — networkx-compatible nodes/edges
- `serialize()` / `Syringe.deserialize(state, protocol, embedding_model)`
