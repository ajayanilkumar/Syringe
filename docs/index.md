---
description: Syringe is session memory for LLM agents. It stores turns and tool outputs as a graph and draws only the context the next turn needs.
---

# Syringe

**Session memory for LLM agents that use tools.**

In a long session, an agent has to decide what to put in each prompt. Sending the whole history is expensive, and models lose track of it. Summarizing it can lose the exact query, ID or number that a later turn needs.

Syringe stores the session as a graph of topics, turns and tool outputs. Before each turn, it **draws** only the relevant parts, within a token budget, and records why it chose them.

There are two main calls:

```python
dose = sg.draw("Compare that with churn")   # before a turn: get the context
sg.inject_messages([...])                   # after a turn: save what happened
```

## Try it

This needs no API key:

```bash
git clone https://github.com/ajayanilkumar/Syringe.git
cd Syringe
python3 -m venv .venv && source .venv/bin/activate
pip install -e .

syringe ingest -u "Which database?" -a "SQLite"
syringe draw "what did we pick for storage?"
```

Expected output of the last command:

```text
session: Syringe-a1b2c3
warning: offline (no LLM): only the most recent turns are returned
## Recent Context
Turn 0: Which database? | response: SQLite
```

The letters and numbers after `Syringe-` depend on your folder.

!!! note "Without an API key"
    `draw` returns only the most recent turns, whatever you ask. Finding older, relevant turns needs an LLM. See [Getting started](getting-started.md#choose-a-provider).

## Where to go next

| I want to | Go to |
|---|---|
| Install Syringe and connect an LLM | [Getting started](getting-started.md) |
| Run something end to end | [Demo notebook](examples/demo.ipynb) |
| Use it in Python | [Python examples](examples/python.md) |
| Use it in a terminal | [Command line](examples/cli.md) |
| Give Claude Code a memory | [Claude Code and MCP](examples/mcp.md) |
| Understand the design | [How it works](architecture.md) |
| See how well it does | [Results](results.md) |
