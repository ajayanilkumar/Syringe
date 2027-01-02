---
description: Keep a Syringe session after your program ends by saving it to a local SQLite file, then reload it later.
---

# Save and reload

Syringe keeps a session in RAM, so it's lost when your program ends unless you save it. `SQLiteGraphStore` saves it to a file on your computer. There's nothing to install or run.

## Save

```python
from syringe import ResearchProtocol, Syringe, SyringeConfig
from syringe.embeddings import HashingEmbeddingModel
from syringe.storage import SQLiteGraphStore

store = SQLiteGraphStore()          # ~/.syringe/sessions.db
sg = Syringe(
    session_id="my-task",
    protocol=ResearchProtocol(),
    embedding_model=HashingEmbeddingModel(),
    config=SyringeConfig(generate_summaries=False),
)
sg.inject_messages([
    {"role": "user", "content": "Which database?"},
    {"role": "assistant", "content": "SQLite"},
])
sg.save(store)                      # call this after each turn
```

## Reload, in a new program

```python
from syringe import ResearchProtocol, Syringe, SyringeConfig
from syringe.embeddings import HashingEmbeddingModel
from syringe.storage import SQLiteGraphStore

sg = Syringe.load(
    SQLiteGraphStore(), "my-task",
    protocol=ResearchProtocol(),
    embedding_model=HashingEmbeddingModel(),
    config=SyringeConfig(generate_summaries=False),
)
print(sg.draw("what did we pick for storage?").to_string())
```

Expected output:

```text
## Recent Context
Turn 0: Which database? | response: SQLite
```

Embeddings are saved too, so loading makes no API calls.

## When something doesn't match

| Situation | What happens |
|---|---|
| No session with that name | `LookupError` |
| Different protocol or embedding model than it was saved with | `ValueError` |
| Another program saved the session first | `save` raises `SessionConflictError` and changes nothing. Load it again and redo your change |
| A tool output isn't JSON, such as a DataFrame | It comes back as a short summary. `save` warns you |

LLMs and `config` aren't saved, so pass them to `load` as you would to `Syringe`.

## Try it from the terminal

`scripts/demo_sessions.py` runs each step as a separate program:

```bash
python scripts/demo_sessions.py save
python scripts/demo_sessions.py draw
python scripts/demo_sessions.py add "Profit by month?" "Jan 4, Feb 5"
python scripts/demo_sessions.py draw
python scripts/demo_sessions.py reset
```

The file holds your conversations unencrypted. See [Storage](../reference/storage.md) for where it lives and how to move it.
