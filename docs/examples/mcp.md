---
description: Give Claude Code and other MCP clients a memory that lasts between chats with the Syringe MCP server.
---

# Claude Code and MCP

The MCP server lets an agent save and recall memory by itself. It runs on your computer and shares its sessions with the [`syringe` command](cli.md).

## Connect Claude Code

You need Python 3.11 or newer. From your Syringe clone, with its virtual environment active:

```bash
pip install -e ".[mcp]"
which syringe                    # copy this path
```

Then go to the project you want to use it in:

```bash
claude mcp add syringe -- /full/path/to/syringe mcp
```

This adds it for that project only. Add `--scope user` before `syringe --` to use it in every project.

To use an LLM provider, also install its package (for example `pip install -e ".[mcp,openai]"`) and set its API key where you start Claude Code.

## Try it

1. In a chat, say: *Remember in Syringe that we chose SQLite.*
2. Start a new chat in the same project and ask: *Check Syringe: which database did we choose?*

The agent decides when to use these tools. Nothing is captured automatically, so ask for it if it doesn't.

## Tools

| Tool | Does |
|---|---|
| `ingest` | Saves new messages |
| `draw` | Returns the saved context for a question |
| `list_sessions` | Lists saved sessions |

Each project gets its own session. Outside a git repository, the agent has to name one. Deleting is only possible from the command line.

Expected result of `draw` with no API key:

```json
{
  "session_id": "my-project-e1f4e8",
  "session_found": true,
  "context": "## Recent Context\nTurn 0: Which database? | response: SQLite",
  "total_tokens": 10,
  "turn_ids": [0],
  "mode": "offline",
  "warnings": ["offline (no LLM): only the most recent turns are returned"]
}
```

## Other MCP clients

Most clients take a config like this:

```json
{
  "mcpServers": {
    "syringe": {
      "command": "/full/path/to/syringe",
      "args": ["mcp"],
      "env": {"SYRINGE_SESSION": "my-task"}
    }
  }
}
```

`SYRINGE_SESSION` is useful for desktop apps, which don't run inside a project folder.

!!! warning "Privacy"
    A connected agent can read every saved session, not only the current project's. If a provider API key is set, saved messages are also sent to that provider.
