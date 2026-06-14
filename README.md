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
| Embeddings | `syringe.embeddings.EmbeddingModel` | `GeminiEmbeddingModel`, `OpenAIEmbeddingModel`, `SentenceTransformerEmbeddingModel` (local), `HashingEmbeddingModel` (offline) |
| Summaries  | `syringe.llm.LLMInterface`       | `GeminiLLM`, `OpenAILLM`, `AnthropicLLM`, `ExtractiveLLM` |
| Domain     | `syringe.Protocol`               | `DataAnalyticsProtocol`, `SoftwareEngineeringProtocol`, `ResearchProtocol` |

Implement a `Protocol` to support a new domain — the graph, clustering,
reference detection, and assembly are domain-agnostic.

## Run the example & tests

```bash
.venv/bin/python examples/gemini_data_analytics.py   # falls back offline w/o a key
.venv/bin/python -m pytest -q
```

## Evaluation (ToolTurnBench)

`syringe.eval` is a self-contained harness for the paper experiments: a
benchmark schema with per-turn gold context annotations, a synthetic generator,
baseline strategies, and context recall/precision metrics.

```bash
.venv/bin/python examples/run_eval.py
```

Sample run (8 sessions, 168 annotated turns, `gemini-embedding-001`):

| Strategy | Recall | Precision | Hard-ref recall | Tokens |
|---|---|---|---|---|
| Full context (oracle) | 1.000 | 0.104 | 1.000 | 323 |
| Sliding window (k=5) | 0.150 | 0.044 | **0.000** | 112 |
| Window + summary (k=5) | 0.575 | 0.086 | 0.500 | 181 |
| **Syringe (ours)** | **1.000** | **0.188** | **1.000** | 1995 |

Syringe matches full-context recall at ~2× the precision, and is the only
budgeted method that recovers *hard* (10+ turns back) references — sliding
window drops them entirely; summarization keeps the turn but loses the artifact.

```python
from syringe.eval import SyringeStrategy, SlidingWindowStrategy, evaluate
from syringe.eval.generate import generate_benchmark

sessions = generate_benchmark(n_sessions=8, target_turns=24)
result = evaluate(SlidingWindowStrategy(k=5), sessions)
print(result.metrics["context_recall"], result.metrics["recall_hard"])
```

## Public API

- `Syringe.draw(user_query) -> Dose`
- `Syringe.inject(user_query, tool_calls, agent_response, tool_outputs) -> TurnNode`
- `get_session_overview()`, `get_turn(id)`, `get_artifact(id)`, `get_lineage(id)`
- `export_graph()` — networkx-compatible nodes/edges
- `serialize()` / `Syringe.deserialize(state, protocol, embedding_model)`
