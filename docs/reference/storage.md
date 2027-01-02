---
description: Where Syringe stores sessions - SQLite by default, with experimental Postgres, Redis, pgvector and S3 backends.
---

# Storage

## SQLite (default)

`SQLiteGraphStore`, the `syringe` command and the MCP server all use one file:

```text
~/.syringe/sessions.db
```

To move it, set `SYRINGE_SESSIONS_DB`, or pass a path in Python:

```python
from syringe.storage import SQLiteGraphStore

store = SQLiteGraphStore("my-sessions.db")
```

- It stores topics, turns, tool outputs, links and embeddings, so a reloaded session behaves like the original.
- The data is **not encrypted**. On macOS and Linux, only your user account can read a new file.
- It's separate from the [observability](observability.md) file, which is optional history for the console.

[Save and reload](../examples/save-and-reload.md) has examples.

## Other backends (experimental)

!!! warning "Not connected to Syringe yet"
    These work on their own, but `Syringe.save()` and `Syringe.load()` only support SQLite today.

| Interface | Stores | Backends |
|---|---|---|
| `GraphStore` | Topics, turns, tool outputs, links | Memory, SQLite, Postgres, Redis |
| `VectorIndex` | Embeddings, for similarity search | Memory, pgvector |
| `BlobStore` | Large tool outputs | Memory, local files, S3-compatible |

Install them with `.[postgres]`, `.[redis]`, `.[s3]`, or `.[storage]` for all. They're asynchronous, and you run the servers yourself:

```python
from syringe.storage import PostgresGraphStore
from syringe.storage.postgres import PgVectorIndex

pg = PostgresGraphStore(dsn="postgresql://user:pass@host/db")
await pg.ensure_schema()
await pg.put_turn(turn_record)

index = PgVectorIndex(dsn="postgresql://user:pass@host/db")
await index.ensure_schema(dim=1536)          # match your embedding model
hits = await index.query(session_id, query_vector, top_k=5)
```

The design is described in [ENGINEERING.md](https://github.com/ajayanilkumar/Syringe/blob/main/ENGINEERING.md#storage-adapters-syringestorage).
