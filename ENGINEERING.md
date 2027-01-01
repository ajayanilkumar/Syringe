# Syringe: Engineering Reference

---

## Architecture Overview

Syringe is a three-tier hierarchical graph memory for LLM agents. The fundamental design choice: **structured artifacts are never summarized away** — they live in Tier 3 and are paged in only when referenced.

```
Ingestion path:
  inject_messages(messages) → TurnNode
    → metadata extraction (entities, keyphrases, enriched embedding)
    → cluster assignment (floor/ceiling/LLM middle-band)
    → reference link wiring (entity-overlap + similarity + temporal)
    → linked-list spine (next/prev)
    → maintenance (merge + split)

Retrieval path:
  draw(query) → Memory
    → query enrichment (last-k context)
    → cluster router (embedding-shortlist + LLM pick + nearest-N union)
    → turn selector (hybrid: 65% semantic + 35% BM25)
    → adjacency expansion (±k temporal neighbors)
    → link traversal (cross-cluster reference edges)
    → relevance ranking (cosine sort before render)
    → completeness check (recall safety back-fill)
    → CoN reading layer (answer_question in runner.py)
```

### API

```python
sg = Syringe(summary_llm=..., reasoning_llm=..., embedding_model=...)

# Primary ingestion — OpenAI/Gemini/Anthropic message format:
sg.inject_messages(messages: list[Message]) -> TurnNode

# Streaming convenience — buffers; flushes a TurnNode at next "user" message:
sg.observe(message: Message)

# Back-compat shim (internally calls inject_messages):
sg.inject(user_query, tool_calls=[], agent_response="", tool_outputs=[])

# Retrieval:
mem = sg.draw(query: str) -> Memory
```

Exchange granularity = one TurnNode = everything from one user message up to (but excluding) the next user message (including chained tool calls and multi-step assistant messages). This is how ReAct/tool agents actually run.

### Schema-Driven Tier Activation

ArtifactNode (Tier 3) activates **iff** an exchange contains a `tool` message. Never "if this is CoSQL/AppWorld." The role vocabulary carries the signal; domain never enters activation logic. A conversational exchange produces 0 artifacts automatically — no special-casing.

---

## LLM Provider Registry (`syringe/llm/registry.py`)

Every LLM in the system — the two cascade tiers *and* the benchmark agents —
is constructed through one registry, so provider selection is a single knob and
onboarding a provider is one call. This is the seam call sites use instead of
hardcoding `GeminiLLM(...)` / `OpenAILLM(...)`.

**Concepts.** A **provider** is a registered backend (`openai`, `gemini`,
`anthropic`, `huggingface`, `huggingface-local`). A **role** is which tier a
model serves: `summary` (light cascade decisions), `reasoning` (heavy
selection/fragmenting), or `agent` (the benchmark agent's own model). Each
provider declares a default model per role.

**Entry points.**
- `create_llm(role, provider=None, model=None, config=None, **kwargs)` — builds an
  `LLMInterface` for a role from the active provider. `kwargs` pass through to the
  builder (temperature, api_key, base_url, ...).
- `resolve_provider(...)` / `resolve_model(...)` — resolve the provider/model
  *names* WITHOUT constructing a client (no API key needed; used by tests + tooling).
- `register_provider(name, builder, role_defaults)` — the extension point. Adding
  a provider = write an `LLMInterface` subclass + one call with a builder and its
  per-role default models (all of `summary`/`reasoning`/`agent` required).
- `make_summary_llm` / `make_reasoning_llm` / `make_agent_llm` (in `factory.py`)
  are thin role-specific wrappers over `create_llm`.

**Resolution precedence** (provider, then model), highest first:
1. explicit argument
2. environment — `SYRINGE_LLM_PROVIDER`, and `SYRINGE_<ROLE>_MODEL`
3. `SyringeConfig` — `llm_provider`, `summary_model` / `reasoning_model`.
   *Config model names are provider-SPECIFIC*, so they apply **only when the
   active provider equals `config.llm_provider`** — switching provider therefore
   falls through to the target provider's role default rather than carrying, say,
   an OpenAI model name into Gemini. This is the one non-obvious rule.
4. the provider's built-in role default.

**Default provider is OpenAI** — `gpt-5.4-nano` (summary) / `gpt-5.4-mini`
(reasoning, agent). `OpenAILLM` uses `max_completion_tokens` (the gpt-5.x family
rejects `max_tokens`), native structured output via
`beta.chat.completions.parse` with a pydantic `response_format`, and
retry-with-backoff. HuggingFace ships two backends: `HuggingFaceAPILLM` (remote
Inference API, or any TGI/vLLM/OpenAI-compatible endpoint via `base_url`) and
`HuggingFaceLocalLLM` (self-hosted in-process `transformers`).

**Switching everything** (cascade + agents, scripts + notebooks) is one string:
`export SYRINGE_LLM_PROVIDER=anthropic` (or set `config.llm_provider`). Each eval
notebook has a single `SYRINGE_LLM_PROVIDER='openai'` cell at the top.

Embeddings are a separate interface (`EmbeddingModel`) and are NOT governed by
this registry — they default to `gemini-embedding-001` independently.

---

## Core Data Structures

**TopicCluster (Tier 1)** — `syringe/core/types.py`
```
cluster_id, topic_summary, centroid (embedding), turn_ids [],
entity_set, merge_count, last_updated
```

**TurnNode (Tier 2)** — `syringe/core/types.py`
```
turn_id, messages: List[Message],              # source of truth
user_query, user_query_embedding,              # derived: first user message
tool_calls [], artifact_ids [],                # derived: tool/artifact messages
agent_response, turn_summary,                  # derived: last assistant message
cluster_id,
entities [], keyphrases [],                    # metadata extraction
enriched_key_embedding,                        # embed(text + facts + entities)
references: List[int],                         # inter-cluster reference edges
next_turn_id, prev_turn_id                     # linked-list spine
```

**ArtifactNode (Tier 3)** — `syringe/core/types.py`
```
artifact_id, turn_id, artifact_type,
raw_content, compact_repr, schema_info,
derived_from: List[str]                        # lineage edges
```

**Message** — `syringe/core/messages.py`
```python
{"role": "system"|"user"|"assistant"|"tool",
 "content": str,
 "tool_calls": [...]?,       # on assistant messages
 "tool_call_id": str?}       # on tool messages
```

---

## Clustering v4 — LLM-Reasoned Self-Contained Clusters (CURRENT DESIGN)

> **Status: PORTED & DEFAULT (2026-06-28).** v4 is now the production path in
> `syringe/core/graph.py` (write: `_assign_cluster_v4` + `_resummarize_cluster`) and
> `syringe/operations/retrieval/{cluster_assign_v4.py,retriever.py}` (read: `run_cluster_router`
> + length-normalized/NER within-cluster ranking). The v3 `cluster_assign.py`,
> `cluster_router.py`, and all merge/split/decay code were deleted. New `TurnNode.resolved_text`
> holds the Stage A self-contained paraphrase (embedded + rendered to CoN). Knobs live in
> `SyringeConfig` (`k_prev_turns=6`, `resummary_full_interval=8`, `resummary_full_boundaries=(15,30,50)`,
> `draw_topk_turns=5`, `ner_overlap_weight=0.25`, `length_norm_cap=40`). Offline determinism is
> preserved via `StubRetrievalLLM` handling `StageADecision`/`_RouteDecision`.

**Motivation.** v3's geometric criterion (cosine to a running-mean centroid) collapsed
conversational data to 1–2 clusters. Three compounding failures: (1) regex NER emitted
greeting noise ("Hey Mel", "Good") as entities, polluting every downstream signal;
(2) the running-mean centroid drifts toward a generic "casual conversation" vector after
~10 turns and stops discriminating; (3) the cluster summary fed to the assignment LLM
becomes mega-broad ("Caroline and Melanie's supportive correspondence covering personal
growth, family, and career"), so every new turn legitimately "joins" it.

The fix is to replace the **geometric** assignment criterion with a **semantic-reasoning**
one. Embeddings are demoted to a minimal role (within-cluster turn ranking at retrieval,
plus an optional scaling pre-filter). This is robust to the cases geometry can't handle:
topic drift, elliptical turns ("do the same thing we did before"), and near-empty turns.

### Two paths, one shared primitive

```
new user message arrives
   │
   ├─► draw(query)  ──► assemble context ──► agent generates response   [READ, user waiting]
   │
   └─► (after the agent completes the full turn)
         └─► inject_messages(turn) ──► Stage A + Stage B                 [WRITE, offline]
```

`draw()` runs BEFORE the new turn is ingested: retrieval routes the incoming (not-yet-
clustered) query against clusters built from prior turns. Both paths share one primitive:
**resolve ellipsis using the previous k turns** (turn-resolution on write, query-resolution
on read) and **route over all cluster summaries with global LLM view**.

### WRITE — Stage A: Assign + Resolve + NER (one LLM call / turn)

Input:
- All cluster summaries + per-cluster turn counts (scaling hook can pre-filter — see below)
- Previous `k` turns (raw text) tagged with their cluster IDs  (`k=6`, i.e. ~3 exchanges)
- The current turn `t_n`

Output (structured `StageADecision`):
```python
{
  "decision": "join <cluster_id>" | "new",
  "reasoning": str,
  "resolved_text": str,   # self-contained paraphrase: "do the same thing" →
                          #   "re-ran the Q3 revenue SQL query"
  "entities": [str],      # SOTA NER on the RESOLVED text — no greeting noise
}
```

One call does assignment, elliptical-reference resolution, and entity extraction — each
made accurate by the previous-k-turns context. `resolved_text` becomes the turn node's
canonical text and what we embed; `entities` feed reference-link overlap + draw-time NER
match. Hallucination guard: a `join <id>` to a non-existent cluster degrades to `new`.

### WRITE — Stage B: Cluster resummarization (one LLM call, affected cluster only)

- **Incremental** most turns: `old_summary + resolved_text → new_summary`.
- **Periodic full re-read** every `N` turns or on crossing a size boundary (`N=8`;
  boundaries at 15/30/50): re-read the cluster's turn nodes **compacted** (turn summaries,
  not raw tool bodies) → rewrite the summary from scratch. This is the anti-drift correction
  that keeps the summary from going mega-broad.

### No merge / no split / no decomposition

Stage A has **global cluster visibility at every step**, so clusters are self-contained by
construction. The v3 merge loop, `_split_oversized_clusters`, and `_do_split` are removed.

### Centroid — demoted

The running-mean centroid is no longer used for assignment. It is retained only as the
embed-target for the optional scaling pre-filter (below). Day-to-day clustering does not
touch it.

### Scaling hook (plumbed, OFF by default)

When cluster count is small (LoCoMo scale, 2–10 clusters) Stage A and the draw router see
**all** summaries. An embedding pre-filter — narrow to top-K clusters by summary/centroid
similarity before the LLM call — is plumbed but disabled; enable only if measured necessary
on large (500-turn) sessions.

Config: `k_prev_turns=6`, `resummary_full_interval=8`, `cluster_scaling_prefilter=False`.

---

## READ — `draw()` retrieval (mirrors the write path)

`draw(query)` fires when a new user turn arrives, BEFORE that turn is ingested. The query
itself can be elliptical ("what about the other one?"), so retrieval reuses the resolution
primitive.

**Step 1 — Query resolution (lite LLM).** Incoming query + previous `k` turns →
`resolved_query` + `query_entities`. Same trick as Stage A; "what about the other one?" is
useless to embed or route raw.

**Step 2 — Cluster routing (LLM, global view).** LLM reads all cluster summaries +
`resolved_query` → picks relevant cluster(s) with reasoning. Fallback: union of
embedding-nearest clusters for recall if the router returns nothing.

**Step 3 — Within-cluster turn ranking.** For each routed cluster, score its turns by
**top-k mean of length-normalized per-turn similarity** (`resolved_query` embedding vs.
each turn's `resolved_text` embedding) **+ NER overlap** (`query_entities` vs. turn
`entities`). Top-k-mean is drift-robust: one strongly-relevant turn surfaces the cluster,
irrelevant turns don't dilute it. Length-normalization stops a 4-word elliptical turn from
either dominating or tanking the score.

**Step 4 — Reference-link expansion.** Walk the reference graph from selected turns. This
is what reaches turn 5 from turn 40 — the long-distance bridge Stage A never sees (it only
reads the previous `k` turns at write time).

**Step 5 — Assemble + CoN reading.** Existing budget assembly + Chain-of-Note layer,
unchanged.

The asymmetry between paths: ingestion has global cluster visibility and *decides
membership*; retrieval has global cluster visibility and *selects* from existing membership
+ uses the reference graph for cross-cluster reach.

---

## `draw()` Projections (`syringe/core/graph.py`, `syringe/schemas.py`)

`draw()` runs the retrieval cascade once (`_draw_memory()`) and renders the resulting
`Memory` into a `Dose`. Three sibling methods reuse that same cascade run (one retrieval,
several shapes) to serve callers that want something other than the default `Dose` text
blob. All outputs are pydantic models.

- **`draw_user_history(query) -> UserHistory`** — purely past USER queries, never
  assistant/tool content. Pulls the verbatim user utterance from each referenced turn's
  `TurnNode.messages` (fallback: derived `user_query`), then makes ONE
  `generate_structured(prompt, UserHistory)` call to produce a rephrased/condensed
  `summary` of what the user has been asking about. The model's `queries` output is
  discarded and replaced with the grounded list we built — the LLM may rephrase the prose
  summary, never the provenance.
- **`draw_summary(query) -> DrawSummary`** — one plain-text paragraph compressing all
  three layers (user + assistant + tool) of the drawn memory, via one `generate()` call
  over the rendered `Dose` text. Thin pydantic wrapper (`text`, `covered_turn_ids`) keeps
  provenance next to the prose even though the payload itself is unstructured.
- **`draw_roles(query) -> RoleTranscript`** — faithful OpenAI-role reconstruction
  (`user`/`assistant`/`tool` messages), **no LLM, no condensation**. Reads
  `TurnNode.messages` directly and maps roles 1:1 (drops `system`); falls back to the
  derived `user_query`/`tool_calls`/`agent_response` fields for turns ingested via the
  legacy positional `inject()`.

All three are wrapped in observability spans (see below) and degrade gracefully: if the
LLM call in `draw_user_history`/`draw_summary` fails, they fall back to a deterministic,
still-valid result (grounded queries with no rephrase; the raw Dose text) rather than
raising.

---

## Metadata Extraction (NER) — folded into Stage A (CURRENT)

NER is **folded into the Stage A LLM call** (clustering v4). Since ingestion already makes
an LLM call per turn for assignment + resolution, that same call emits `entities` extracted
from the **resolved** text. This eliminates the regex-NER greeting noise ("Hey Mel", "Good")
that polluted v3, and produces SOTA-quality entities with no extra model dependency and no
extra call. Entities feed reference-link entity-overlap (write) + draw-time NER match (read).

The pluggable `MetadataExtractor` interface (`RegexExtractor`, `GLiNERExtractor`) is retained
for ablations and for the `extract_metadata=False` / no-LLM path, but the production default
is now LLM-folded NER on resolved text.

```python
# Retained for ablations / offline:
ENTITY_TYPES_CONVERSATION   = ["person","organization","location","event","date","product"]
ENTITY_TYPES_DATA_ANALYTICS = ["table","column","metric","variable","tool","file"]
ENTITY_TYPES_APPWORLD       = ["app","task","user","object","action","setting"]
```

---

## Reference Link Wiring (`syringe/core/graph.py`)

At ingest, each new TurnNode's `references` list is populated with:
- Temporal adjacency: prev/next turn ids (linked-list)
- Semantic similarity: top-M prior turns above `reference_link_threshold` (cosine on enriched embeddings)
- Entity overlap: prior turns sharing at least one entity

Config: `reference_link_m=3`, `reference_link_threshold=0.5`.

At retrieval, `link_traversal_hops=1` expands selected turns along reference edges — the cross-cluster reach that fixes topic-scatter. Unlike adjacency (temporal), links are semantic and cross cluster boundaries.

---

## Retrieval Cascade (`syringe/operations/retrieval/retriever.py`) — v4 routing on a v3 cascade body

> **Status (2026-06-28).** Layer 1 routing is now v4: `run_cluster_router` does LLM
> query-resolution + global routing over ALL cluster summaries (no centroid shortlist) and
> returns `resolved_query`/`query_entities`. The retriever embeds the *resolved* query
> (still enriched with recent turns) and the final turn ranking uses the v4 score
> (`_v4_turn_score`: sqrt length-normalized cosine + `ner_overlap_weight` entity bonus).
> Everything downstream of routing is UNCHANGED and intentionally kept: Layer-0 recent
> seeding, turn selector, adjacency expansion, reference-link traversal (CoN's cross-cluster
> reach), artifact fragmenter, and the completeness back-fill. The embedding-nearest cluster
> fallback (`cluster_router_fallback_k`) still fires when the router returns []. Turns are
> rendered to CoN from `resolved_text` (self-contained).

**Layer 0 — recent seeding:** Always include last `always_include_recent_k=4` turns. No LLM gate (removed: it early-exited to recent turns when evidence was old → recall=0.00).

**Query enrichment:** Enrich query with last `query_enrich_recent_k=2` turns' text before embedding. Reused for both dense (embedding) and BM25 signals. LLM prompts keep the clean query.

**Cluster router fallback:** If LLM router returns [], fall back to embedding-nearest `cluster_router_fallback_k=2` clusters rather than exiting. Favors recall.

**Hybrid turn selector:** `hybrid_semantic_weight=0.65` (dense cosine) + 0.35 (BM25 lexical). `hybrid_keep_threshold=0.15` (recall-tuned, not top-k). `turn_selector_fallback_k=3` if selector returns [].

**Relevance ranking:** Selected turns are sorted by cosine similarity to query embedding before rendering. Prevents CoN from reading the gold turn last (context overload buries it).

**`router_top_n_clusters=2`:** Always union the embedding-nearest N clusters into the route as a thread-scatter backstop.

---

## CoN Reading Layer (`syringe/eval/convmem/runner.py`)

Chain-of-Note (LongMemEval §5.5) with two fixes applied:

1. **Parser fix:** `_parse_con_answer` returns `None` (not last line) when no `ANSWER:` found, triggering a retry with `_CON_RETRY_PROMPT`. Old behavior leaked note lines (e.g. `"[Note 16]: This passage is about..."`) as answers.

2. **Turn cap:** `con_top_k=12` — if retrieved context exceeds 12 lines, truncate before CoN reads it. Prevents context overload (28–35 turns would bury the gold turn).

```python
def _parse_con_answer(output: str) -> Optional[str]:
    for line in reversed(output.splitlines()):
        if line.strip().upper().startswith("ANSWER:"):
            return line[len("ANSWER:"):].strip()
    return None
```

---

## Harness Contract (ingest/draw sequencing — binding for every adapter)

The cadence every Syringe harness must follow. Violations are caught by the
recorder's sequence lint (warns on double-draw), the observability validator
(`python -m syringe.observability.validate`), and `test_harness_contract.py`.

1. **Turn unit.** Conversational benchmarks (tau, tau2, CoSQL, convmem,
   CORAL): one turn = one user exchange — the user message plus ALL intra-turn
   agent/tool steps plus the final reply, ingested as one
   `inject_messages(exchange)`. Autonomous agents with no user in the loop
   (AppWorld's REPL): one agent STEP is the turn unit — the environment
   observation plays the user role, and step-granularity is what lets step 14
   retrieve step 6's output.
2. **Eager ingestion.** A completed exchange is ingested IMMEDIATELY. Never
   gate ingestion on window overflow: memory must be complete at all times,
   or recall metrics measure window luck instead of memory (the original
   tau/tau2 bug).
3. **Draw once per turn, before acting.** A dose goes stale ONLY when a new
   ingest happens — memory state doesn't change between ingests, so intra-turn
   agent steps (tool results arriving) REUSE the cached dose. The live
   intra-turn state is carried by the harness's verbatim recent window, which
   native tool-calling agents need anyway for threaded `tool_call_id`s.
4. **Dedup at read time, not write time.** Harnesses that keep a verbatim
   recent window pass the window's turn ids to
   `draw(query, exclude_turn_ids=...)`; the dose drops them (and their
   artifact fragments). Ingestion stays complete; the prompt never shows a
   turn twice. The window boundary is FROZEN at turn start and extends
   forward with intra-turn messages, so the live thread always stays whole.
5. **Allowed deviations.** Consecutive ingests between draws are legal (a
   harness may batch-complete several exchanges). CORAL draws only on
   gold-annotated turns — the draw IS the measurement there, and drawing on
   unannotated turns is API spend with zero metric value; it still ingests
   every turn (the load-bearing half of the contract). Convmem's
   accumulation mode ingests whole sessions then probes with draws (QA
   probing is its measurement design). Both are documented protocol choices,
   not sequencing bugs.

The expected captured sequence is `I0 D0 I1 D1 ...` (D0 may be absent — the
empty-graph first draw is skipped) for conversational and step-agent
harnesses, with `I I D` runs permitted per rule 5.

## Eval Harnesses

### Convmem (`syringe/eval/convmem/`)

**Loader:** `loader.py` — LongMemEval + LoCoMo → common `ConvSample` format.

**Agent interface:** `ConvContextManager` ABC with `record(role, content)`, `context(query)`, `reset()`. Conditions: `full_history`, `recent_history`, `langmem`, `resum`, `llamaindex`, `mem0`, `zep`, `syringe`, `syringe_no_cluster`.

**Runner:** `runner.py` — replay sessions → `context(q)` → `answer_question()` with CoN → LLM-judge. Three metrics per QA: `judge` (0/1), `f1` (partial match), `recall_at_k` (gold evidence turn presence). Per-QA detail stored in `metrics["per_qa_details"]` for post-hoc diagnosis.

**Notebook:** `examples/convmem_accumulation_breakpoint.ipynb` — 8 diagnostic cells (F1 deep-dive, gold vs retrieved context, cluster health, turn-picking accuracy).

### AppWorld (`syringe/eval/appworld/`)

Two-venv setup: AppWorld sandbox server in `.venv-appworld` (pydantic v1), Gemini client in `.venv`. Server runs via `appworld server` on a port; agent calls REST. Structured output (`{plan, code}`) for deterministic step parsing.

**Metrics:** `runner.py` reports both official AppWorld metrics — **TGC** (Task Goal Completion, per-task pass/fail from the sandbox's DB-state unit tests) and **SGC** (Scenario Goal Completion, `scenario_goal_completion()` — a scenario groups task-id variants sharing an id prefix, e.g. `82e2fac_1/_2/_3`, and counts as completed only if EVERY variant passes; the stricter, robustness-facing metric). Also `test_pass_rate` per task (partial credit from the sandbox's unit-test pass/fail lists, `AppWorldEvalReport.passes`/`.failures`).

### CoSQL (`syringe/eval/cosql/`)

Two modes: native (short dialogues, ~5 turns, exec accuracy) + CoSQL-Long (interleaved same-DB dialogues with callback turns, sweeps to ~45 turns).

**Two-axis scoring on CoSQL-Long callbacks** (`agent.py` + `analysis.py`): Axis-1 is exec accuracy (did the predicted SQL match, independent of retrieval); Axis-2 is **callback recall@k** (`TurnResult.source_in_context`) — did the assembled context actually contain the callback's referenced source turn, independent of whether the SQL was correct. Every `CoSQLContext` subclass implements `referenced_turn_indices(question) -> Optional[List[int]]`, returning the 0-based dialogue-turn indices its last `context()` call included (`None` = not trackable, e.g. a fact-store baseline — such conditions are OMITTED from the Axis-2 aggregate, not scored 0). `longify.py`'s `CoSQLTurn.source_turn_index` is the callback's source turn's FINAL post-augmentation index, resolved by object identity (not the pre-insertion sampling index — insertions can shift a source turn's position after its callback was constructed, a ~15% effect in a seed sweep, so identity resolution is load-bearing, not cosmetic). `analysis.py` aggregates recall@k per condition (`recall_at_k_by_condition`) and per reference-distance bucket (`recall_by_distance_bucket`, the Axis-2 companion to the accuracy-by-distance `bucket_callbacks_by_distance` — the F2 figure).

### τ-bench (`syringe/eval/taubench/`)

Airline + retail customer-service. Multi-turn tool-agent-user dialogue. Passes full exchange messages to `inject_messages` (not per-call inject).

### τ²-bench (`syringe/eval/tau2/`)

Dual-control successor to τ-bench (adds a telecom domain; user simulator also acts on the environment). Own venv (`.venv-tau2` — its litellm/fastapi pins conflict with the main venv); `SyringeLLMAgent` subclasses tau2's `LLMAgent`, same recent-window + Syringe-compressed-older-context design as the τ-bench adapter. Metrics: pass@1, avg reward.

### CORAL (`syringe/eval/coral/`)

Conversational-retrieval-only (no generation/citation task): a fixed BM25 retriever over CORAL's 200K-passage corpus scores recall@{5,10,20}/MRR, varying only how each condition forms the retrieval query from the conversation so far. Sessions are round-robin-interleaved from multiple source conversations (the interference regime). See `runner.py`'s `SyringeQuery` (uses the v4 router's `resolved_query` + `query_entities`) vs `RawQuestion`/`RecentWindow`/`FullHistory`/`GoldRewrite`.

---

## Baselines (`syringe/eval/memory_baselines.py`)

| Class | Philosophy |
|---|---|
| `RecentHistoryContext` | Truncation: last N turns that fit budget |
| `LangMemSummarizer` | Running summary + verbatim recent (real `langmem` package) |
| `ReSumSummarizer` | Budget-triggered full-history compress + hard reset (Algorithm 1 from paper) |
| `LlamaIndexMemory` | FIFO buffer + FactExtractionMemoryBlock (in-process, no server) |
| `Mem0Memory` | LLM fact-extraction → in-memory Qdrant |
| `AMemMemory` | A-Mem: agentic memory via LLM note-linking / "memory evolution" (real `agentic-memory` pkg) |
| `ZepGraphitiMemory` | Graphiti + Kuzu temporal knowledge graph |

Full 9-baseline set (all live across B1/CoSQL, B3/τ², B4/CORAL, B2/LoCoMo, B5/LongMemEval):
`full_history`, `recent_history`, `sliding_window_k3`, `resum`, `langmem`, `llamaindex`,
`mem0`, `amem`, `zep`. (Deterministic BM25 conditions `raw`/`recent_window`/`gold_rewrite`
are CORAL-only.)

**Mem0 model:** Use `gemini-3.5-flash` (NOT `gemini-2.5-flash`). Thinking mode produces malformed JSON in `json_object` mode → dozens of `Error parsing extraction response` per run → silently drops facts.

**Mem0 Qdrant fix:** Pass `QdrantClient(location=":memory:")` via config — bypasses file-lock deadlock when >1 session per process.

---

## Known Issues & Design Decisions

**360→1 cluster degeneracy (FIXED):** Was caused by join-biased LLM prompt with no embedding floor. Fixed by floor/ceiling guardrails in `cluster_assign.py`. Floor raised from 0.30 → 0.45 after N6 skew.

**Synthesis gap (OPEN):** ~55% of QA failures need aggregation across many turns. No single gold evidence turn. CoN doesn't help here — it reads individual passages, can't aggregate. Requires a synthesis-focused answer prompt.

**F1 verbosity (OPEN):** LLM adds preamble ("Based on the conversation..."), gold is a short phrase. Fix: add "Answer in one short phrase or date" constraint.

**Mem0 temporal corruption (UPSTREAM BUG):** Mem0 stamps facts with current date instead of session date ("June 20, 2026" instead of "May 7, 2023"). Not fixed here.

**Mem0 recall@k=0 (NOT A BUG):** Mem0 stores rewritten facts, not raw turns. Content-prefix matching never fires. This is a metric-artifact, not a retrieval failure.

**CluStream (DEFERRED):** Replace hard cluster assignment with online micro-clusters + on-demand macro-clustering. Only build if P1 (metadata) + P2 (links) leave residual scatter after measurement.

**A-Mem baseline (LIVE):** Built and running as a first-class baseline (`AMemMemory`, real
`agentic-memory` package, OpenAI backend) across all five harnesses. Its LLM note-linking /
"memory evolution" is the closest baseline analogue to Syringe's reference edges — but
text-only, conversation-shaped, with no artifact tier. Ingest is stateful/order-dependent
(see the serial-ingest note below).

---

## Observability & IDs (`syringe/observability/`)

An in-house, self-contained tracing layer ("LangSmith for Syringe") — no external
dependency, off by default, zero overhead when unused.

**IDs.** Every `SessionGraph` gets a `session_id` (`ses_...`, auto-generated or
caller-supplied via `Syringe(..., session_id=...)`). Every `draw()`/`inject()`/projection
call mints a fresh `op_id` (`op_...`) at its root. Each traced step is a `Span` with its
own `span_id`, nested under its operation's root via `parent_id`. Existing domain IDs
(`TurnNode.turn_id`, `ArtifactNode.artifact_id`) are unchanged and thread through span
fields (`turn_id=...`, `cluster_id=...`) for correlation.

**Span tree.** `syringe.observability.span(name, **fields)` is a context manager:

```python
from syringe.observability import Tracer, MemorySink, JSONLSink, use_tracer

tracer = Tracer(session_id=sg.session_id, sink=JSONLSink("trace.jsonl"))
with use_tracer(tracer):
    dose = sg.draw("compare that revenue from earlier")   # emits a 'draw' root span
    hist = sg.draw_user_history("...")                    # its own op_id, own root span
```

With no `use_tracer(...)` active, `span()` returns a `_NullSpan` whose methods are all
no-ops — this is the same zero-overhead contract the older `tracelog.log_step` already had,
now generalized. `MemorySink` (default; bounded ring buffer, good for tests/notebooks) and
`JSONLSink` (one JSON object per finished span, append-only) ship built in; both are
best-effort (`emit()` never raises into traced code). Writing a new sink (OTEL exporter,
LangSmith SDK, a DB) means implementing `Sink.emit(span)`.

**Legacy bridge.** `syringe.utils.tracelog.log_step(...)` (used throughout the retrieval
cascade and `graph.py`) now dual-emits: it still writes to the old file-logger when
`enable_trace_log()` was called, AND records a child span under whatever span is currently
open, whenever a `Tracer` is active. Every existing call site (cluster router, turn
selector, completeness check, `inject`) is trace-aware for free — no cascade code changed.

**Span status is three-valued:** `ok` (default) / `degraded` (caught an exception, returned
a fallback — see below) / `error` (uncaught, span records it and re-raises). A degraded
span is expected/handled; only `error` means something actually broke the call.

**Prompt capture (`syringe/llm/tracing.py`, `llm_calls` table).** The records above keep
what the cascade *decided* (`draws.reasoning`, `routed_clusters`, `cascade_trace`) but not
what it was *asked*. `TracingLLM` wraps every client built by `create_llm(...)` — one
chokepoint, no call-site changes — and writes each exchange to the `llm_calls` table:
prompt in, raw response out, plus model/role/latency.

- **`call_site`** is the *calling function* (`stage_a`, `run_cluster_router`, `run_narrator`,
  `turn_summary`), derived from the stack frame. The span stack can't be used for this:
  the cascade stages don't open their own spans, so every call inside a draw would be
  labelled `draw`. `degrade.safe_call` frames are skipped for the same reason (it's handed
  a bound LLM method, so it would otherwise name every guarded call `safe_call`).
- **`op_id`** joins each call back to the `draws`/`turns` row it produced, so "which
  prompts built this dose" is one query. Legacy rows predate the column and read `NULL`.
- **`parse_ok` / `fallback_path`** make a previously invisible failure legible.
  `parse_json_into` returns an *all-defaults* schema instance when the model's JSON won't
  parse, so a router that degraded emits `cluster_ids=[]` — byte-identical to a correct
  "routed nowhere". `fallback_path` is `native` when the provider's own structured output
  worked, `prompt_embedded_json` when it fell back to the base class; `parse_ok=0` means
  that fallback then failed and the caller got defaults, not a decision.

On when observability is on; `SYRINGE_CAPTURE_PROMPTS=0` drops prompt bytes (they're the
bulk of the volume — each carries the cluster summaries plus the recent window) while
leaving spans and records intact. `SYRINGE_PROMPT_MAX_CHARS` (default 20000) caps one row.
Browse it in the UI's **prompts** tab, or inline per-draw under "Prompt chain".

## Graceful Degradation (`syringe/observability/degrade.py`)

The single seam every risky call (LLM request, embedding call, protocol hook) should route
through so a local failure degrades to a valid fallback instead of crashing the caller's
turn — and so that fallback is always visible on the trace, not a silently swallowed
`except Exception: pass`.

```python
from syringe.observability import safe_call, degrade

# one call:
result = safe_call(llm.generate_structured, prompt, Schema, fallback=Schema(), max_tokens=512)

# whole method:
@degrade(fallback_factory=lambda self, query: Memory(items=[]))
def retrieve(self, query, graph): ...
```

Both open a `degrade.<name>` span; on exception the span is marked `degraded` (with the
exception type/message) and the fallback is returned. Applied at:
- **Read path:** `_draw_memory()` (retriever crash → empty `Memory`, so `draw()` ALWAYS
  returns a valid `Dose`), `draw_user_history`/`draw_summary`'s LLM calls, the completeness
  check, and artifact fragmenting (fragment failure → fall back to the whole-artifact
  render rather than dropping the artifact).
- **Write path:** `_ingest_exchange` resource extraction and the enriched-key embedding
  call — a failure there no longer aborts ingestion of the turn.
- **Eval harnesses:** the per-task/per-sample checkpoint loops (appworld, tau-bench,
  cosql, convmem runners) already caught exceptions to avoid losing a whole run on one bad
  task; those catches now also emit a `degraded` span (with `task_id`/`sample_id`) so a
  flaky task shows up on the trace, not just in the checkpoint's `error` field.

---

## Storage Adapters (`syringe/storage/`)

A pluggable persistence layer for taking Syringe from "everything in one Python
process's memory" to production infrastructure (Postgres/Redis/S3/pgvector).

**Status: SQLite is connected to `Syringe`; the other backends are standalone.**
`Syringe` still works on plain in-memory dicts. `Syringe.save(store)` converts
them to records (`convert.py`) and `SQLiteGraphStore.save_session` writes them in
one transaction; `Syringe.load` does the reverse. Each item is one row, and rows
that haven't changed aren't rewritten. A `revision` number per session stops two
processes overwriting each other. This is separate from `observability.db`, which
is an optional history for the UI and can be deleted without losing a session.

**CLI and MCP server.** `syringe/cli.py` and `syringe/mcp_server.py` are thin
layers over `SessionService` (`syringe/sessions.py`), which loads the session,
ingests or draws, and saves. Nothing is cached between calls, so every process
sees the latest save; an ingest that loses a save race reloads and tries again.
`syringe/providers.py` picks the LLM and embedding model from the environment.

**Three interfaces, split by access pattern** (not one monolithic "storage
adapter"), mirroring the existing `EmbeddingModel`/`LLMInterface` convention —
small async ABC, injected explicitly, offline in-memory default:

| Interface | Responsibility | Backends |
|---|---|---|
| `GraphStore` | turns/artifacts/clusters/edges CRUD, keyed by `session_id` | `InMemoryGraphStore` (default) · `SQLiteGraphStore` (local file) · `PostgresGraphStore` (durable) · `RedisGraphStore` (hot cache, TTL) |
| `VectorIndex` | kNN over turn/cluster embeddings, keyed by `session_id` | `InMemoryVectorIndex` (brute-force cosine) · `PgVectorIndex` (pgvector) |
| `BlobStore` | large/arbitrary artifact `raw_content` offload | `InMemoryBlobStore` · `LocalBlobStore` (filesystem) · `S3BlobStore` (S3/MinIO/R2) |

They compose freely as long as everything is keyed by the same `session_id`
(e.g. Postgres for turns + pgvector for embeddings + S3 for blobs; or Redis
fronting Postgres for the active session). `session_id` (already on
`SessionGraph` from the observability layer) is the sole tenant/partition key —
every read/write filters by it; no adapter introduces a global namespace.

**Async-first.** All methods are `async` (asyncpg / redis.asyncio / aioboto3),
because production AI apps embedding Syringe are overwhelmingly async
(FastAPI, etc.). Heavy backends are lazily imported via module `__getattr__`,
so `import syringe.storage` never requires asyncpg/redis/aioboto3/pgvector to be
installed — same convention as `syringe.llm`.

**Records ≠ core dataclasses** (`syringe/storage/records.py`). The persisted
shapes (`TurnRecord`, `ArtifactRecord`, `ClusterRecord`, `EdgeRecord`) are
normalized, wire-safe versions of the in-memory dataclasses: embeddings as
`List[float]`, foreign keys as plain str/int, no live numpy arrays or arbitrary
objects. **This also fixes two real gaps in the legacy
`syringe/utils/serialization.py` snapshot format**, which silently drops
`TurnNode.enriched_key_embedding` (the embedding retrieval actually *prefers*)
and `TurnNode.messages` (the source-of-truth exchange) — both are first-class
fields on `TurnRecord`, so no adapter can reintroduce that loss. `ArtifactRecord`
deliberately omits `raw_content`: it carries `blob_ref` (opaque BlobStore key) +
the always-inline `compact_repr`, formalizing the hot/cold split already implicit
in `ArtifactNode` (compact_repr read every draw; raw_content read rarely).

**Backends of note:**
- `PostgresGraphStore` — raw `asyncpg` (no ORM), one table per tier, JSONB for
  list/dict fields, `DOUBLE PRECISION[]` for embeddings, upsert via
  `ON CONFLICT`. `await ensure_schema()` applies `schema.sql` idempotently.
- `PgVectorIndex` — cosine kNN via pgvector's `<=>` operator (reports
  `1 - distance` as similarity), HNSW index when available. **Ordering
  gotcha handled:** the `vector` type codec can only be registered *after*
  `CREATE EXTENSION vector`, so the extension is created on a raw connection
  before the codec-enabled pool is built. `ensure_schema(dim=...)` needs the
  embedding dimension (pgvector columns are fixed-width; Syringe itself does not
  pin a dimension, so match your `EmbeddingModel`).
- `RedisGraphStore` — keys namespaced `syringe:{session_id}:...` so
  `delete_session` is a single `SCAN`+`DEL` sweep; optional sliding `ttl_seconds`
  so idle sessions expire on their own (intended as a hot cache in front of a
  durable Postgres store; durability lives in Postgres, Redis is disposable).

**Testing.** `syringe/tests/storage/` defines ONE shared `GraphStore` contract
(`graph_store_contract.py`) run against every backend, so in-memory / Postgres /
Redis are proven to implement the *same* semantics, not just their own. Real
Postgres/Redis are exercised via `testcontainers` (spun up per session) and
skipped — never mocked — when Docker is unavailable; S3 is tested against a real
`moto` server. A green run therefore means real I/O was verified.

---

## Config Reference (`syringe/core/config.py`, `SyringeConfig`)

```python
# Cascade
always_include_recent_k: int = 4
query_enrich_recent_k: int = 2
cluster_shortlist_cap: int = 8
turn_shortlist_cap: int = 12
hybrid_semantic_weight: float = 0.65
hybrid_keep_threshold: float = 0.15
turn_selector_fallback_k: int = 3
cluster_router_fallback_k: int = 2
router_top_n_clusters: int = 2
adjacency_expand_k: int = 1
link_traversal_hops: int = 1
completeness_check: bool = True

# Cluster assignment
cluster_assign_ceiling: float = 0.85
cluster_assign_floor: float = 0.45
llm_cluster_assignment: bool = True

# Re-clustering split
split_turn_limit: int = 30
split_max_subgroups: int = 3
enable_cluster_split: bool = True

# Metadata
extract_metadata: bool = True
extract_facts_llm: bool = False     # optional: extra LLM call per turn for atomic facts
reference_link_m: int = 3
reference_link_threshold: float = 0.5

# Ablation toggles
use_clustering: bool = True
use_artifacts: bool = True
use_reference_detection: bool = True
use_entity_overlap: bool = True
use_semantic_refs: bool = True
use_budget_allocation: bool = True
use_lineage: bool = True
```

---

## Quick-Start Code

```python
from syringe import Syringe
from syringe.embeddings import GeminiEmbeddingModel
from syringe.llm import make_summary_llm, make_reasoning_llm  # registry (OpenAI by default)

sg = Syringe(
    summary_llm=make_summary_llm(),        # default: gpt-5.4-nano
    reasoning_llm=make_reasoning_llm(),    # default: gpt-5.4-mini
    embedding_model=GeminiEmbeddingModel("gemini-embedding-001"),
)

# Turn without tool
sg.inject_messages([
    {"role": "user", "content": "What is the capital of France?"},
    {"role": "assistant", "content": "The capital of France is Paris."},
])

# Turn with tool
sg.inject_messages([
    {"role": "user", "content": "Load Q3 sales data"},
    {"role": "assistant", "content": None,
     "tool_calls": [{"id": "tc1", "function": {"name": "sql_exec",
                     "arguments": '{"query": "SELECT * FROM sales WHERE quarter=3"}'}}]},
    {"role": "tool", "tool_call_id": "tc1",
     "content": "revenue,region\n4200000,West\n3100000,East\n..."},
    {"role": "assistant", "content": "Loaded 500 rows across 2 regions."},
])

# Retrieval
mem = sg.draw("Compare churn rates with the regional revenue from earlier")
context_str = "\n".join(item.content for item in mem.items)
```

---

## Domain Protocols (`syringe/protocols/`, `syringe/eval/*/protocol.py`)

A **Protocol** adapts Syringe's grounding (what counts as an entity/anchor, how tool JSON is
compacted) to a benchmark domain **without touching the core**. `Syringe(protocol=...)`.
Both syringe-agent adapters construct their protocol automatically, so the eval notebooks
that select `--conditions syringe` / `syringe_agent` use them with no extra wiring.

- **`SQLProtocol`** (`syringe/protocols/sql.py`; formerly `CoSQLProtocol`, renamed + moved
  out of the benchmark folder since it's a reusable text-to-SQL protocol). Used by
  `SyringeCoSQLContext` (`syringe/eval/cosql/agent.py`: `Syringe(protocol=SQLProtocol())`).
  Adds **typed query-entity keying + elliptical-callback resolution** (`reference.py`):
  `QueryKey(table, columns, filters, aggregation, turn_id)`, narrow `detect_reference`,
  recency-based `resolve`, and **verbatim SQL injection** — on an elliptical callback, the
  referenced prior query's *exact* SQL is prepended (copy, not regenerate), and the bound
  source counts toward recall@k. No-op on non-callback turns. Motivated by
  `notebooks/evals/cosql_failure_analysis.ipynb` (callback collapse is a *binding* failure,
  not a retrieval one). Tests: `test_cosql_reference.py`.
- **`Tau2Protocol`** (`syringe/eval/tau2/protocol.py`; self-contained, no taubench import).
  Used by the syringe-agent (`syringe/eval/tau2/agent.py`: `Syringe(protocol=Tau2Protocol())`).
  τ²-telecom is **state-diagnostic** (read device/line state, apply a corrective toggle,
  scored on resulting env state), not entity-CRUD — so tau-bench's retail/airline protocol
  mis-grounds it. Tau2Protocol: **(P1)** grounds only on the *line under diagnosis* (excludes
  the session-constant customer/user and the plan/device/bill sub-entity lookups, which
  otherwise fragment the single diagnostic thread); **(P2)** extracts `(attribute→value)`
  state pairs from tool JSON, kept verbatim in the compact view and emitted as `key=value`
  entities (plain counters lose the value the env-assertions score). PII/ids/long text
  skipped.

---

## Recent Changes (2026-07-25 session) — eval-harness robustness + fixes

*(Chronological log of infra/harness changes made while bringing up the AAAI runs. Core
inject/draw/dose architecture above is unchanged; these are harness, checkpointing,
observability, and baseline-fidelity fixes.)*

**zep temporal-date fix (`memory_baselines.py`, `eval/convmem/agent.py`).**
`ZepConvContext.record` dropped the per-turn `date`, and `ZepGraphitiMemory` always stamped
`add_episode(reference_time=now())` — crippling zep's *temporal* graph on the date-anchored
benchmarks (LoCoMo/LongMemEval), while harmless on B1/B3 (not date-anchored). Fixed: `date`
threads through `record → add_turns(date=) → _parse_conv_date → add_episode(reference_time=)`.
`_parse_conv_date` handles LoCoMo `'1:56 pm on 8 May, 2023'` and LongMemEval
`'2023/05/20 (Sat) 02:21'` (weekday stripped) + ISO. **Only zep uses the structured date**
(it's the sole baseline with a temporal field); the other 8 rely on the harness's inline
`[date]` content prefix, by design.

**zep batched ingest (`ZepGraphitiMemory`).** The harness records one turn at a time and zep
blocked on a per-turn `add_episode` round-trip, starving Graphiti's `SEMAPHORE_LIMIT=20`
concurrency. Now `add_turns` **buffers** episodes and `_flush_async` ingests them via
`add_episode_bulk` before the first query (behavior-preserving: same episodes, same
`reference_time`s; sequential fallback if bulk unavailable). Per-sample `reset()` rebuilds
the memory so the buffer is naturally scoped. Notebooks set `SEMAPHORE_LIMIT=50`.

**mem0 left serial (documented decision).** mem0/langmem/amem ingest is stateful +
order-dependent (extract-against-existing / link-to-prior / running-summary) with no
order-aware batch API — parallelizing would corrupt the baseline. Serial is inherent, not a
missed optimization. mem0 `infer=True` kept (off-the-shelf fidelity).

**CORAL observability + per-session checkpointing (`eval/coral/runner.py`, `run_coral.py`).**
(1) CORAL emitted **no spans** → empty observability sessions; added one `emit_agent_exchange`
per scored gold-turn retrieval (input=query, output=rank+top pids). (2) `run_condition` now
checkpoints a **per-session sidecar** (`<out>.<cond>.progress.json`, atomic tmp+replace) so a
pause/crash resumes at the next unscored SESSION instead of restarting the whole condition
(session granularity because `ctx.reset()` fires at session boundaries — clean resume points).
Sidecar pruned once the condition's `--out` lands. Verified: interrupt-then-resume yields
identical n_scored/recall/mrr.

**Observability store: `busy_timeout=30000` (`store.py`).** Parallel condition subprocesses
all write spans to one WAL SQLite DB; without a busy timeout a concurrent writer hit
"database is locked" and silently dropped a span. Now waits up to 30s for the lock.

**Notebook fork-race + tag fixes (B2/B5).** (1) Parallel workers each independently decided
"no checkpoint → `--fresh`", forking multiple run_ids; fixed with a **serial `--fresh`
bootstrap** (run the first condition alone to create the shared file, then parallelize the
rest with no `--fresh`). (2) `AGENT_TAG` was hardcoded `"gpt-5.4-mini"` but the driver tags
files via `os.path.splitext(model)[0]` → `"gpt-5"` (splitext eats `.4-mini`); notebooks now
derive the tag the same way. (3) `latest_ckpt` glob `*_qa{N}*.jsonl` also matched the
`.qa.jsonl` scratch sibling (sorted last) → table cells read the wrong shape; now excludes
`.qa.jsonl`.

**Evaluation-validity: turn-cutoff vs evidence retention (B2/B5).** `_truncate_sample`
front-slices the haystack, but LoCoMo/LongMemEval gold evidence sits *deep* (LoCoMo median
turn 331 of ~646; LongMemEval median 331 of ~493). At small MAX_TURNS the answer is truncated
out (LoCoMo@90 ≈ 34% retention; LongMemEval@[50,150] ≈ 3–26%) → a floor effect, not a memory
result. Fix: MAX_TURNS scaled to retain evidence (LoCoMo≈500 ≈ 99%; LongMemEval=600 = 100%),
and BUDGET scaled to haystack size for a fair ~13–15% dose (LongMemEval 4000→16000, matching
τ²'s "4000 starved the dose" rationale). B2's turns500 re-run uses `--tag-max-turns` → its own
checkpoint, never clobbering the turns90 data.

**Raw-QA reconstruction from the DB (`syringe/observability/export.py`).** The block
checkpoints keep only aggregate metrics; the per-QA `.qa.jsonl` scratch is pruned. Added
`export.py` to reconstruct per-QA detail (question / retrieved-context / pred / recomputed f1)
from `agent_exchange` spans, **de-duped at read time** (a crash-resume can split a block's QA
across two same-labeled sessions; union + one-row-per-question). Per-QA `judge`/`recall_at_k`
are not recoverable (LLM-judge not re-run; retrieved evidence ids not span-stored) → left
null, not fabricated. Verified: reconstructed per-QA f1 averages match block-level f1 to 1e-4.

**Per-question-type tables (B2/B5 notebooks).** Added cells rendering `by_category` /
`by_category_f1` as condition×type tables (LoCoMo: single_hop/multi_hop/temporal/
open_domain/adversarial; LongMemEval: the 6 LME types) — exposes abstention-heavy baselines
(high adversarial, ~0 elsewhere) vs. real-memory ones.

**B1/B3 syringe wiring.** `CONDITIONS=['syringe']` (B1, appends into the shared
`cosql_{mode}_gpt-5.4-nano.jsonl`) / `['syringe_agent']` (B3, own file). Smoke-verified: DB
session + checkpoint + scoring all land; baselines untouched. Uses SQLProtocol / Tau2Protocol
(confirmed live in the span trace).

**Tau2Protocol plain-text state-extraction fix (`eval/tau2/protocol.py`).** P2's
(attribute→value) diagnostic-state retention only parsed JSON tool output — but
telecom's actual diagnostic surface (`check_network_status`, `check_apn_settings`,
`check_wifi_calling_status`, toggle/set confirmations) returns human-readable
`"Label: Value"` lines and `"X is now ON."` sentences, never JSON. So the exact
facts env-assertions score on (`data_roaming_enabled`, `airplane_mode`, permission
grants) were falling into the raw-text truncation fallback — invisible to
retrieval/ranking. Traced from real B3 transcripts: `toggle_roaming`/`enable_roaming`
were the single most commonly missed expected action across the whole benchmark.
Added `_label_value_pairs()` (colon-line + sentence-toggle regexes) as the
plain-text counterpart to `_state_pairs()`; wired into `extract_artifact` and
`extract_entities`. 5 new regression tests (`test_tau2_protocol.py`) pin the fix —
the old suite had zero coverage of plain-text tool output. Not yet re-run at
benchmark scale as of this writing; the 0.193 B3 avg_reward reported in PAPER.md
§5.2 predates this fix.

**B3 failure analysis notebook + benchmark-fit finding.** Added
`notebooks/aaai_evals/B3_tau2_failure_analysis.ipynb` — read-only, loads the
existing `tau2_*_telecom.json` files, splits Syringe's losses into (a) tasks a
baseline solves (51% of Syringe's sub-0.3 tasks — a real, addressable gap) vs.
(b) tasks nothing solves (30% — genuinely hard multi-fault compounding, avg 5.6
faults vs 3.8 for the addressable set). Considered and declined building a
"memory-affected holdout" subset selected to favor Syringe — any such subset
must be defined by a reward-blind criterion (e.g. turn-distance from the
deciding fact to the corrective action), not reverse-engineered from which
condition already wins, or it's methodologically indefensible. Decided instead
to state plainly in PAPER.md that τ²-telecom's single-continuous-session
structure (avg ~53 messages, one customer/line throughout) exercises
within-conversation tool-state tracking, not the cross-session/interleaved
memory pressure Syringe is built for — B1-long and CORAL are the benchmarks
that test the real thesis and where Syringe's actual wins show up.
