# Syringe

**Session memory for LLM agents that use tools.**

In a long session, sending an agent the whole history is expensive, and
summarizing it can lose the exact query, ID or number a later turn needs.
Syringe stores the session as a graph of topics, turns and tool outputs. Before
each turn it **draws** only the relevant parts, within a token budget, and
records why it chose them.

- **Tool outputs are kept exactly as returned**, never summarized away
- **Follow-ups like "rerun that" still work**, because each turn is rewritten to stand on its own
- **Works from Python, the terminal, or Claude Code** through MCP
- **Sessions survive restarts** in a local SQLite file

[How it works](docs/architecture.md) · [Examples](docs/examples/python.md) · [Demo notebook](docs/examples/demo.ipynb) · [Results](docs/results.md)

## Install

You need Python 3.9+ (3.11+ for the MCP server).

```bash
git clone https://github.com/ajayanilkumar/Syringe.git
cd Syringe
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[openai]"       # or .[gemini] / .[anthropic] / .[huggingface]
```

Syringe isn't on PyPI yet. `pip install syringe` installs an unrelated project.

## Quick start

Set `OPENAI_API_KEY`, then:

```python
from syringe import DataAnalyticsProtocol, Syringe
from syringe.embeddings import OpenAIEmbeddingModel
from syringe.llm import make_reasoning_llm, make_summary_llm

sg = Syringe(
    protocol=DataAnalyticsProtocol(),
    embedding_model=OpenAIEmbeddingModel(),
    summary_llm=make_summary_llm(),
    reasoning_llm=make_reasoning_llm(),
)

# After a turn: save it (OpenAI-style messages, including tool calls)
sg.inject_messages([
    {"role": "user", "content": "Revenue by month?"},
    {"role": "assistant", "content": "January was 10 and February was 12."},
])

# Before the next turn: get the relevant context
dose = sg.draw("How does that compare with churn?")
print(dose.to_string())
```

### Without an API key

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

```text
## Recent Context
Turn 0: Revenue by month? | response: January was 10 and February was 12.
```

Offline, `draw` returns only the most recent turns. Finding older, relevant turns
needs an LLM.

## Terminal and Claude Code

```bash
syringe ingest -u "Which database?" -a "SQLite"   # save one exchange
syringe draw "what did we pick for storage?"      # print the relevant context
syringe ls                                        # list sessions
```

To give Claude Code the same memory:

```bash
pip install -e ".[mcp]"
claude mcp add syringe -- /full/path/to/.venv/bin/syringe mcp
```

Each project folder gets its own session. If a provider's API key is set, saved
messages are sent to that provider. See [Command line](docs/examples/cli.md) and
[Claude Code and MCP](docs/examples/mcp.md).

## Results

From our paper, against eight baselines:

| Metric | Syringe | Best baseline |
|---|---|---|
| CoSQL-Long accuracy | **55.2** | 46.9 (full history) |
| LoCoMo F1 | **47.1** | 43.6 (Mem0) |
| LoCoMo judge | 54.5 | **55.3** (Mem0, sliding window) |
| τ²-bench pass@1 | **23.7** | 22.8 (A-Mem, ReSum) |
| CORAL R@5 | **64.1** | 63.7 (LlamaIndex) |

CoSQL-Long is the clear gain, with 2.4× fewer prompt tokens than full history.
The τ²-bench and CORAL differences are within noise, and Syringe adds latency.
[Results](docs/results.md) has the full table and the limits.

## Documentation

| | |
|---|---|
| [Getting started](docs/getting-started.md) | Install, connect an LLM, first draw |
| [Demo notebook](docs/examples/demo.ipynb) | Runs end to end with no API key |
| [Python examples](docs/examples/python.md) | Code with expected output |
| [Save and reload](docs/examples/save-and-reload.md) | Keep sessions across restarts |
| [Command line](docs/examples/cli.md) | The `syringe` command |
| [Claude Code and MCP](docs/examples/mcp.md) | Memory for agents |
| [How it works](docs/architecture.md) | The design, with a real recorded draw |
| [Results](docs/results.md) | Benchmarks and limits |
| [LLM providers](docs/reference/providers.md) | OpenAI, Gemini, Anthropic, Hugging Face, offline |
| [Storage](docs/reference/storage.md) | SQLite, and experimental Postgres, Redis and S3 |
| [Observability](docs/reference/observability.md) | See why each piece of context was chosen |
| [ENGINEERING.md](ENGINEERING.md) | Internals and design decisions |
| [SETUP.md](SETUP.md) | Run the benchmarks |

## Contributing

Contributions are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) covers setup,
tests and pull requests, and the [Code of Conduct](CODE_OF_CONDUCT.md) applies to
everyone taking part. Notable changes are listed in [CHANGELOG.md](CHANGELOG.md),
and maintainers can find the release steps in [PUBLISHING.md](PUBLISHING.md).

## Security

See [SECURITY.md](SECURITY.md) for how to report a vulnerability and what data
Syringe stores.

## License

[Apache License 2.0](LICENSE)
