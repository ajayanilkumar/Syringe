---
description: Install Syringe, connect an LLM provider, and draw context for your first agent turn.
---

# Getting started

## Install

You need Python 3.9 or newer. The MCP server needs 3.11.

```bash
git clone https://github.com/ajayanilkumar/Syringe.git
cd Syringe
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[openai]"       # or .[gemini] / .[anthropic] / .[huggingface]
```

!!! warning "Not on PyPI yet"
    `pip install syringe` installs an unrelated project. Install from GitHub for now.

For offline use, `pip install -e .` is enough. It only installs `numpy` and `pydantic`.

## Choose a provider

Syringe uses an LLM to group turns into topics and to find the right ones later. OpenAI is the default:

```bash
export OPENAI_API_KEY=your-key
```

With a hosted provider, your messages and tool outputs are sent to it. See [LLM providers](reference/providers.md) for the others.

| | With an LLM | Offline |
|---|---|---|
| API key | Needed | Not needed |
| `draw` returns | Turns relevant to the question, plus recent ones | Only the most recent turns |
| Good for | Real use | Trying the API, tests |

## Your first draw

```python
from syringe import DataAnalyticsProtocol, Syringe
from syringe.embeddings import OpenAIEmbeddingModel
from syringe.llm import make_reasoning_llm, make_summary_llm

sg = Syringe(
    protocol=DataAnalyticsProtocol(),
    embedding_model=OpenAIEmbeddingModel(),
    summary_llm=make_summary_llm(),        # light model for most calls
    reasoning_llm=make_reasoning_llm(),    # stronger model for routing
)

# After a turn: save it
sg.inject_messages([
    {"role": "user", "content": "Revenue by month?"},
    {"role": "assistant", "content": "January was 10 and February was 12."},
])

# Before the next turn: get the relevant context
dose = sg.draw("How does that compare with churn?")
prompt = f"{dose.to_string()}\n\nUser: How does that compare with churn?"
```

With an LLM, the exact text of the dose varies from run to run. [How it works](architecture.md#a-real-draw) shows a recorded one.

### The same thing offline

Swap the setup for this, and it runs with no key:

```python
from syringe import ResearchProtocol, Syringe, SyringeConfig
from syringe.embeddings import HashingEmbeddingModel

sg = Syringe(
    protocol=ResearchProtocol(),
    embedding_model=HashingEmbeddingModel(),
    config=SyringeConfig(generate_summaries=False),
)
sg.inject_messages([
    {"role": "user", "content": "Revenue by month?"},
    {"role": "assistant", "content": "January was 10 and February was 12."},
])
print(sg.draw("How does that compare with churn?").to_string())
```

Expected output:

```text
## Recent Context
Turn 0: Revenue by month? | response: January was 10 and February was 12.
```

## Choose a protocol

A protocol tells Syringe what kind of tool outputs to expect.

| Protocol | Use it for |
|---|---|
| `ResearchProtocol` | General conversation. The CLI and MCP server use this one |
| `DataAnalyticsProtocol` | DataFrames and tables |
| `SQLProtocol` | Text-to-SQL agents |
| `SoftwareEngineeringProtocol` | Coding agents |
