---
description: Save and recall agent memory from the terminal with the syringe command - ingest, draw, ls and rm, with expected output.
---

# Command line

Installing Syringe adds a `syringe` command. These examples were run without an API key.

## Save something

```bash
syringe ingest -u "Which database?" -a "SQLite"
```

```text
session: my-project-e1f4e8
Saved 1 turn(s), 1 in total
```

Or save a list of messages from a file, here `messages.json`:

```json
[
  {"role": "user", "content": "Where do we deploy?"},
  {"role": "assistant", "content": "Fly.io, in the Mumbai region."}
]
```

```bash
syringe ingest messages.json          # or: cat messages.json | syringe ingest
```

```text
session: my-project-e1f4e8
Saved 1 turn(s), 2 in total
```

Saving the same messages twice stores them twice.

## Recall it

```bash
syringe draw "what did we pick for storage?"
```

```text
session: my-project-e1f4e8
warning: offline (no LLM): only the most recent turns are returned
## Recent Context
Turn 0: Which database? | response: SQLite

Turn 1: Where do we deploy? | response: Fly.io, in the Mumbai region.
```

Only the context goes to standard output, so you can pipe it into another program. The session name and warnings go to standard error.

## List and delete sessions

```bash
syringe ls
```

```text
my-project-e1f4e8	2 turns	2027-01-02T20:35:18Z
```

```bash
syringe rm my-project-e1f4e8
```

```text
Deleted my-project-e1f4e8
```

## Which session is used

All sessions live in one file, `~/.syringe/sessions.db`. Syringe picks the session in this order:

1. The name you give with `-s my-task`
2. The `SYRINGE_SESSION` environment variable
3. Your project folder. Every folder inside one git repository shares a session

## Options

| Command | Does |
|---|---|
| `syringe ingest [file] [-u TEXT -a TEXT] [-s NAME] [--json]` | Save messages |
| `syringe draw QUERY [-s NAME] [--json]` | Print the relevant context |
| `syringe ls [--json]` | List sessions |
| `syringe rm NAME` | Delete a session |
| `syringe mcp` | Start the [MCP server](mcp.md) |

To choose an LLM, see [LLM providers](../reference/providers.md#command-line-and-mcp-server).
