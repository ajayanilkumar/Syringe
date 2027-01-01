# Syringe

Hierarchical, graph-structured session memory for tool-augmented LLM agents.
Syringe tracks a session's turns, tool artifacts, and topics in a three-tier
graph, then **draws** exactly the context the next turn needs — within a fixed
token budget, with full observability into why.

## Why

Tool-using agents (SQL, pandas, code interpreters, retrievers, API callers)
produce *structured artifacts* across long sessions. Sliding windows drop old
turns, summarization loses the actual data, and keeping everything blows the
context window. Syringe keeps full artifacts in storage, summaries as the
default representation, and reconstructs the right slice on demand via an
LLM-reasoned retrieval cascade — not a fixed heuristic.

Three tiers:

- **Tier 1 — Topic clusters:** LLM-reasoned, self-contained semantic clusters of turns with rolling summaries (`TopicCluster`)
- **Tier 2 — Turn nodes:** user query + tool calls + summary + entities/keyphrases (`TurnNode`)
- **Tier 3 — Artifact nodes:** raw tool outputs with schema + compact repr, activated only when a turn actually produced one (`ArtifactNode`)

Write and read are two ends of the same design: ingestion (`inject_messages`)
assigns each turn to a cluster with global visibility; retrieval (`draw`) runs
a multi-stage cascade (query resolution → cluster routing → within-cluster
ranking → reference-link expansion → budgeted assembly) to reconstruct context,
then a completeness pass double-checks nothing obviously relevant was missed.
See [ENGINEERING.md](ENGINEERING.md) for the full design.

## Install

```bash
uv venv .venv
VIRTUAL_ENV=.venv uv pip install -r requirements.txt -e .
```

Install a provider extra for whichever LLM you use (OpenAI is the default):

```bash
uv pip install -e ".[openai]"     # or .[gemini] / .[anthropic] / .[huggingface]
```

The core library only needs `numpy` + `pydantic`; every provider (OpenAI,
Gemini, Anthropic, HuggingFace, sentence-transformers) is optional and imported
lazily — an offline `HashingEmbeddingModel` + `ExtractiveLLM` pair lets you run
with **no API key at all** (this is what the test suite uses).

## Quick start

```python
from syringe import Syringe, SyringeConfig, DataAnalyticsProtocol
from syringe.embeddings import GeminiEmbeddingModel
from syringe.llm import make_summary_llm, make_reasoning_llm

# Two-tier cascade LLMs from the provider registry. Default provider is OpenAI
# (gpt-5.4-nano summaries + gpt-5.4-mini reasoning); switch everything with one
# env var: SYRINGE_LLM_PROVIDER=openai|gemini|anthropic|huggingface.
sg = Syringe(
    protocol=DataAnalyticsProtocol(),
    embedding_model=GeminiEmbeddingModel(),        # gemini-embedding-001
    summary_llm=make_summary_llm(),
    reasoning_llm=make_reasoning_llm(),
    config=SyringeConfig(context_budget=8000),
)

# BEFORE a turn: draw context
dose = sg.draw(user_query="Compare churn with revenue from earlier")
prompt = f"{dose.to_string()}\n\nUser: ...\nAssistant:"

# AFTER a turn: ingest it (OpenAI/Gemini/Anthropic message-list shape)
sg.inject_messages([
    {"role": "user", "content": "Compare churn with revenue from earlier"},
    {"role": "assistant", "content": None,
     "tool_calls": [{"id": "tc1", "function": {"name": "pandas_transform",
                     "arguments": '{"operation": "merge"}'}}]},
    {"role": "tool", "tool_call_id": "tc1", "content": "merged 12 rows"},
    {"role": "assistant", "content": "Here's the comparison..."},
])
```

Set the active provider's key in your environment (`OPENAI_API_KEY` by default;
`GEMINI_API_KEY`/`ANTHROPIC_API_KEY`/`HF_TOKEN` for the others). A `.env` file is
picked up automatically if you `load_dotenv()`.

The signature methods are **`draw()`** (assemble context → `Dose`) and
**`inject_messages()`** (ingest one exchange as a message list — the primary
path; a legacy positional `inject(user_query, tool_calls, agent_response,
tool_outputs)` and a streaming `observe()`/`flush()` pair also exist).
`dose.to_string(view="chat" | "compact")` renders the prompt-ready text.

## Use it from a terminal or an agent

Both use the same saved sessions, so an agent can recall what you saved in the
terminal.

### Terminal

```bash
syringe ingest -u "Which database?" -a "SQLite"   # save one exchange
syringe ingest messages.json                      # or pipe a JSON message list
syringe draw "what did we pick for storage?"      # print the relevant context
syringe ls                                        # list sessions
syringe rm my-task                                # delete one
```

Each project folder (git repository) gets its own session automatically. Use
`-s my-task` or `SYRINGE_SESSION` to pick another. `ingest`, `draw` and `ls`
accept `--json`.

### Claude Code and other MCP clients

This needs Python 3.11+. Install the extra, then register the server from your
project folder:

```bash
uv pip install -e ".[mcp]"
claude mcp add syringe -- /full/path/to/.venv/bin/syringe mcp
```

The agent gets three tools: `ingest`, `draw` and `list_sessions`. It decides when
to call them; nothing is captured automatically. Outside a git project it has to
name a session.

### Choosing a provider

| Variable | Values | If not set |
|---|---|---|
| `SYRINGE_LLM_PROVIDER` | `openai`, `gemini`, `anthropic`, `huggingface`, `offline` | the first of OpenAI, Gemini and Anthropic with an API key, else `offline` |
| `SYRINGE_EMBEDDING_PROVIDER` | `openai`, `gemini`, `offline` | the first of OpenAI and Gemini with an API key, else `offline` |

- **With a provider, messages are sent to it.** Set both to `offline` to prevent that.
- **Offline, `draw` only returns the most recent turns**, whatever you ask. It says
  so in a warning.
- A session keeps the embedding model it was created with, so one started offline
  keeps offline embeddings after you add a key.

## `draw()` projections

Beyond the default `Dose`, three sibling methods reuse the same retrieval
cascade (one retrieval, several shapes) and return typed pydantic models:

```python
sg.draw_user_history(query)  # -> UserHistory: ONLY past user queries, LLM-rephrased
                              #    into a condensed intent summary. No assistant/tool text.
sg.draw_summary(query)       # -> DrawSummary: one plain-text paragraph compressing
                              #    user + assistant + tool content, with provenance.
sg.draw_roles(query)         # -> RoleTranscript: faithful OpenAI-role reconstruction
                              #    (user/assistant/tool messages) — no LLM, no condensation.
```

Use `draw_roles` when a downstream agent wants real chat-format messages instead
of a flattened text blob; `draw_user_history` for intent-tracking/personalization
surfaces that must never leak assistant output; `draw_summary` for a cheap
plain-text digest (e.g. a session recap).

## Observability & graceful degradation

Every `SessionGraph` has a `session_id`; every `draw`/`inject`/projection call
gets its own operation id, and the whole call tree is capturable as a span tree
via an in-house tracer (`syringe.observability`) — off by default, zero
overhead when not enabled:

```python
from syringe.observability import Tracer, JSONLSink, use_tracer

tracer = Tracer(session_id=sg.session_id, sink=JSONLSink("trace.jsonl"))
with use_tracer(tracer):
    dose = sg.draw("compare that revenue from earlier")
# trace.jsonl now has one JSON line per span: cascade stages, LLM calls,
# timings, status (ok/degraded/error), and their reasoning.
```

Risky calls (LLM requests, embedding calls, protocol hooks) are wrapped so a
local failure degrades to a valid, typed fallback instead of crashing the
caller's turn — and that fallback is always visible on the trace as a
`degraded` span, not a silently swallowed exception. `draw()` is guaranteed to
return a valid (possibly empty) `Dose` even if the retrieval cascade itself
raises. See [ENGINEERING.md](ENGINEERING.md#observability--ids-syringeobservability)
for the full design.

## Persistence & scaling (`syringe.storage`)

Syringe keeps a session in RAM, so it's lost when the process ends unless you
save it. `SQLiteGraphStore` saves it to a local file, with nothing to install or
run:

```python
from syringe.storage import SQLiteGraphStore

store = SQLiteGraphStore()                  # ~/.syringe/sessions.db
sg = Syringe(session_id="my-task", protocol=protocol, embedding_model=embedder)
sg.inject_messages([...])
sg.save(store)                              # call after each ingest

# later, in a new process
sg = Syringe.load(store, "my-task", protocol=protocol, embedding_model=embedder)
sg.draw("compare that with churn")
```

- Embeddings are saved too, so loading makes no API calls. Use the same protocol
  and embedding model as before; a mismatch raises an error.
- LLMs and `config` aren't saved. Pass them to `load()` as you would to `Syringe()`.
- If another process saved the session first, `save()` raises
  `SessionConflictError` and changes nothing.
- Tool outputs that aren't JSON, such as DataFrames, come back as their short
  summary. `save()` warns when this happens.

To try it offline, run `python scripts/demo_sessions.py --help`.

### Other storage backends (experimental)

For shared or hosted setups, `syringe.storage` also has pluggable, **async**
adapters that you scale on your own infra. Three interfaces, split by access
pattern, each with an in-memory default and real backends:

| Interface | What it stores | Backends |
|---|---|---|
| `GraphStore` | turns / artifacts / clusters / edges (keyed by `session_id`) | in-memory · **SQLite** · **Postgres** (`asyncpg`) · **Redis** (hot cache w/ TTL) |
| `VectorIndex` | turn / cluster embeddings for kNN | in-memory (brute-force cosine) · **pgvector** |
| `BlobStore` | large artifact payloads (`raw_content` offload) | in-memory · local filesystem · **S3** (S3/MinIO/R2) |

```python
from syringe.storage import PostgresGraphStore, RedisGraphStore
from syringe.storage.postgres import PgVectorIndex
from syringe.storage.blob import S3BlobStore

pg = PostgresGraphStore(dsn="postgresql://user:pass@host/db")
await pg.ensure_schema()                       # idempotent DDL
await pg.put_turn(turn_record)                 # durable, session-scoped

idx = PgVectorIndex(dsn="postgresql://user:pass@host/db")
await idx.ensure_schema(dim=3072)              # match your embedding model
hits = await idx.query(session_id, query_vec, top_k=5)
```

Mix backends freely (Postgres for turns + pgvector for embeddings + S3 for
blobs; or Redis fronting Postgres for the active session) — everything is keyed
by `session_id`, the single tenant/partition key. Heavy backends are lazily
imported, so `import syringe.storage` never requires `asyncpg`/`redis`/
`aioboto3`/`pgvector` unless you use them.

Only SQLite is connected to `Syringe` today. The others work on their own, but
`Syringe.save()` and `Syringe.load()` don't support them yet.
See [ENGINEERING.md](ENGINEERING.md#storage-adapters-syringestorage) for the
architecture, the record schema (which also fixes two silent gaps in the legacy
serializer), and testing approach.

## LLM providers & the registry

Every LLM in Syringe — the two cascade tiers **and** any benchmark agent — is
built through one **provider registry**, so switching providers is a single knob
and onboarding a new provider is a one-liner.

**Switch the whole system** with one env var (or `SyringeConfig.llm_provider`):

```bash
export SYRINGE_LLM_PROVIDER=openai        # default; or gemini | anthropic | huggingface | huggingface-local
export SYRINGE_REASONING_MODEL=...        # optional per-role model override
```

**Build LLMs by role** — the registry resolves provider + model for you:

```python
from syringe.llm import make_summary_llm, make_reasoning_llm, make_agent_llm, create_llm

summary   = make_summary_llm()             # light tier  (default: gpt-5.4-nano)
reasoning = make_reasoning_llm()           # heavy tier  (default: gpt-5.4-mini)
agent     = make_agent_llm()               # benchmark agent model
custom    = create_llm(role="reasoning", provider="anthropic")   # override inline
```

Model resolution precedence: explicit arg → `SYRINGE_<ROLE>_MODEL` env → config
(applied only when it matches the active provider) → the provider's role default.

**Onboard a new provider** — subclass `LLMInterface`, then one call:

```python
from syringe.llm import register_provider

register_provider("myprovider", lambda model, **kw: MyLLM(model, **kw),
                  {"summary": "small", "reasoning": "big", "agent": "big"})
# now SYRINGE_LLM_PROVIDER=myprovider switches everything to it
```

Built-in providers (all optional, lazily imported):

| Provider | Class | Notes |
|---|---|---|
| `openai` (default) | `OpenAILLM` | native structured output, retry/backoff |
| `gemini` | `GeminiLLM` | native JSON mode, thinking-budget control |
| `anthropic` | `AnthropicLLM` | Claude models |
| `huggingface` | `HuggingFaceAPILLM` | HF Inference API or any TGI/vLLM endpoint (`base_url=`) |
| `huggingface-local` | `HuggingFaceLocalLLM` | self-hosted `transformers`, in-process |
| — (offline) | `ExtractiveLLM` | no API key; used by the test suite |

**Two-tier routing**: a light `summary_llm` handles cheap cascade decisions
(recency gate, cluster routing) and a heavier `reasoning_llm` handles turn
selection / artifact fragmenting; pass a single `llm=` to use one for both.

**Embeddings & domains** are pluggable the same way:

| Role | Interface | Implementations |
|------|-----------|-----------------|
| Embeddings | `syringe.embeddings.EmbeddingModel` | `GeminiEmbeddingModel`, `OpenAIEmbeddingModel`, `SentenceTransformerEmbeddingModel` (local), `HashingEmbeddingModel` (offline) |
| Domain     | `syringe.Protocol`               | `DataAnalyticsProtocol`, `SoftwareEngineeringProtocol`, `ResearchProtocol` |

Implement a `Protocol` to support a new domain — the graph, clustering,
reference detection, and assembly are domain-agnostic.

## Tests

```bash
.venv/bin/python -m pytest -q
```

The suite runs fully offline by default (`HashingEmbeddingModel` +
`ExtractiveLLM`/`StubRetrievalLLM`) and is deterministic (~14s, no network). A
handful of tests additionally exercise a real Gemini call; these are gated
behind `SYRINGE_LIVE_TESTS=1` (not just an API key being present — a
quota-exhausted key still passes a bare has-key check and then hangs in
retry/backoff) and are skipped otherwise:

```bash
SYRINGE_LIVE_TESTS=1 .venv/bin/python -m pytest -q   # exercises live Gemini calls
```

## Evaluation harnesses

> **Setting this up on a fresh machine?** [SETUP.md](SETUP.md) is the
> collaborator guide: pinned requirements per venv
> (`requirements/eval-main.txt`, `requirements/tau2.txt`,
> `requirements/appworld.txt`), per-benchmark data downloads, API-key needs,
> smoke commands with measured costs, and the known traps.

`syringe/eval/` holds checkpointed, resumable benchmark runners comparing
Syringe against baselines (full-context, sliding-window, recent-history,
mem0, LangMem, LlamaIndex, Zep, A-Mem, ReSum) across six benchmarks:

- **Convmem** (LoCoMo-style long-conversation QA) — LLM-judge + F1 + retrieval recall@k
- **AppWorld** — Task Goal Completion (TGC) and Scenario Goal Completion (SGC,
  the stricter scenario-level metric: a scenario counts only if EVERY one of
  its task variants passes) in a sandboxed app environment
- **CoSQL** (native + CoSQL-Long) — text-to-SQL execution accuracy over
  multi-turn dialogues; CoSQL-Long adds distant callback turns, scored on
  BOTH axes independently: callback execution accuracy (Axis-1) and
  callback recall@k (Axis-2 — did the assembled context actually contain
  the callback's source turn, regardless of whether the SQL was correct).
  See `syringe/eval/cosql/analysis.py` for the by-distance aggregations.
- **τ-bench** / **τ²-bench** — environment reward / pass@1 on tool-use dialogues
  (τ²-bench is the dual-control successor with a telecom domain; runs in its
  own venv, see `syringe/eval/tau2/`)
- **CORAL** — conversational-retrieval recall@k/MRR under multi-conversation
  interference (see `syringe/eval/coral/`)

Each has a driver notebook under `notebooks/evals/` (`convmem.ipynb`,
`convmem_accumulation.ipynb`, `appworld.ipynb`, `cosql.ipynb`,
`taubench.ipynb`) that resumes from checkpointed results, so a partial run
never loses progress. See [ENGINEERING.md](ENGINEERING.md#eval-harnesses) for
harness-specific setup (e.g. AppWorld's two-venv sandbox requirement). The
final paper-table runs live under `notebooks/aaai_evals/` — see
[AAAI_EXECUTION_SCOPE.md](AAAI_EXECUTION_SCOPE.md) for the table plan, cost
budget, and API-vs-Colab split.

## Public API

- `Syringe.draw(user_query) -> Dose`
- `Syringe.draw_user_history(user_query) -> UserHistory`
- `Syringe.draw_summary(user_query) -> DrawSummary`
- `Syringe.draw_roles(user_query) -> RoleTranscript`
- `Syringe.inject_messages(messages) -> TurnNode` (primary ingestion path)
- `Syringe.inject(user_query, tool_calls, agent_response, tool_outputs) -> TurnNode` (legacy)
- `Syringe.observe(message) -> Optional[TurnNode]` / `Syringe.flush() -> Optional[TurnNode]` (streaming ingestion)
- `get_session_overview()`, `get_turn(id)`, `get_artifact(id)`, `get_lineage(id)`
- `export_graph()` — networkx-compatible nodes/edges
- `save(store)` / `Syringe.load(store, session_id, protocol, embedding_model)`
- `serialize()` / `Syringe.deserialize(state, protocol, embedding_model)`
- `session_id` — stable id for this graph instance, threaded through every observability span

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
