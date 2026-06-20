# Syringe Schema Redesign — Message-List Exchanges (design doc, review before coding)

**Status: APPROVED 2026-06-20 (a/a/a). Implementing per §6.** This is the analysis + plan
for generalizing Syringe from a hardcoded tool-agent turn shape to an open
message-list schema, so it plugs into ANY agentic LLM system (chat, tool-agent,
multi-session dialogue) — the difference between "a SQL-memory we keep patching"
and a general agent-memory library with real industry use.

---

## 1. Why (the root cause behind this week's bug chain)

Every bug we fixed this week is the SAME missing abstraction:

| bug | site | real cause |
|---|---|---|
| selector returns [] on dialogue | turn_selector prompt | "tools it ran / what it produced" — tool-agent framing |
| `turn_summary="please provide the content"` | summarizer prompt | hardcoded empty `Tools used:`/`Response:` lines |
| convmem fakes `inject(user_query, agent_response="")` | convmem adapter | one hardcoded turn shape; dialogue shoehorned in |
| tau makes a SEPARATE inject per tool call | tau adapter | can't express "one exchange, chained tool calls" |

Syringe has ONE turn shape — `(user_query, tool_calls, agent_response, tool_outputs)`
— and every non-tool domain is contorted to fit it, then prompts leak the
assumption. The tool-agent render template is **duplicated across 5 prompt sites**
(recency_gate, turn_selector, completeness, summarizer ×2), which is exactly why the
same bug reappeared in different files. We've been fixing symptoms of a missing
schema layer.

## 2. The decided design (locked with user)

1. **Granularity = EXCHANGE.** One exchange = one `TurnNode` = one cascade-able unit.
   An exchange runs **from one user message up to (but excluding) the next user
   message**, so it may contain chained steps:
   ```
   user → assistant(tool_calls) → tool → assistant(tool_calls) → tool → assistant(final)
   ```
   i.e. MULTIPLE tool calls and MULTIPLE assistant messages before the user sees the
   final answer. (This is how ReAct/tool agents actually run; AppWorld/tau already
   work this way — tau is currently faking it with per-call injects.)

2. **Open message list over a FIXED role vocabulary.** Ingestion takes a list of
   messages in the OpenAI/Anthropic/Gemini standard shape:
   ```python
   {"role": "system"|"user"|"assistant"|"tool",
    "content": str,
    "tool_calls": [...]?,        # on assistant messages
    "tool_call_id": str?}        # on tool messages
   ```
   The user may compose ANY permutation of those roles per exchange (the "open"
   part), but CANNOT invent new roles (no `summary`, no `note`). Closed vocab =
   generic enough for industry, bounded enough that cascade prompts can reason over
   a known role set. This IS the industry lingua franca — every framework speaks it.

3. **This is a library, not just a paper.** The ingestion API must feel like: "I
   already have OpenAI-format messages; I hand them to Syringe." No bespoke shape.

## 3. The new core model

### 3.1 Ingestion API
```python
# NEW primary path — one pre-segmented exchange's messages:
sg.inject_messages(messages: list[Message]) -> TurnNode

# Convenience for streaming: append messages; Syringe segments on role=="user".
sg.observe(message: Message)   # buffers; flushes a TurnNode at the next user msg

# BACK-COMPAT SHIM (keeps all adapters + tests working during migration):
sg.inject(user_query=..., tool_calls=..., agent_response=..., tool_outputs=...)
    # internally builds [user, assistant(tool_calls), tool*, assistant] messages
    # and calls inject_messages(). Deprecated but kept green.
```

### 3.2 TurnNode (the exchange)
`TurnNode` gains `messages: List[Message]` as the source of truth. The existing
fields become **derived views** (computed once at inject, kept for back-compat):
- `user_query`  := first user message content (what gate/router match on)
- `user_query_embedding` := embedding of that
- `tool_calls`  := flattened tool calls across the exchange's assistant messages
- `artifact_ids`:= one ArtifactNode per `tool` message (Tier-3, unchanged)
- `agent_response` := last assistant message content (the final answer)
- `turn_summary` := from the role-aware summarizer (below)

So the artifact tier is FIRST-CLASS for tool exchanges and naturally DORMANT for
chat exchanges (no `tool` messages → no artifacts → two-tier) — the schema itself
decides two-tier vs three-tier, no special-casing.

**ArtifactNode activation is SCHEMA-driven, not DOMAIN-driven (confirmed).** The
rule: an ArtifactNode is created iff an exchange contains a `tool` message — never
"if this is CoSQL/AppWorld." The role vocabulary carries the signal; the domain
never enters activation. Clean split:
- **Activation** = schema-driven (tool message present → make an artifact). Domain-agnostic.
- **Typing + fragmentation** = protocol-driven (given the raw `tool` content, what
  KIND of artifact is it — DataFrame / SQL result / blob — and how to fragment it).
  Domain-aware, but only AFTER activation.
This keeps generality where it matters (any tool-emitting agent gets the artifact
tier automatically) while preserving the protocol's smart per-type handling (e.g.
DataFrame column-fragmentation). LoCoMo produces 0 artifacts because there's no tool
message — NOT because we "detected conversational"; CoSQL produces a DataFrame
artifact because there's a tool message — NOT because we "know it's SQL."

### 3.3 The single rendering function (kills the duplication)
```python
# syringe/core/messages.py
def render_exchange(turn: TurnNode, *, max_chars: int, include_artifacts=False) -> str:
    """Render an exchange from WHATEVER roles are present. Empty parts don't render.
    Used by EVERY prompt site (gate, selector, completeness, summarizer) so render
    logic lives in ONE place."""
```
Replaces the 5 duplicated `f"Turn {id}: asked '{user_query}' | tools: ... | result: ..."`
templates. A chat exchange renders `User: ... / Assistant: ...`; a tool exchange
renders `User: ... / Assistant called sql_executor → 42 rows / Assistant: ...`.
No empty `Tools used:` lines ever — the bug class becomes structurally impossible.

## 4. Role-aware prompts (the cascade generalizes)

All four cascade prompts + the summarizer stop saying "tools it ran / what it
produced" and instead render via `render_exchange`. The instructions become
task-agnostic: "select exchanges relevant to the query (referenced OR evidence)",
"summarize what was said/done in this exchange." (We already started this on the
selector + summarizer; this completes it consistently and removes the duplication.)

## 5. Blast radius (every file that changes)

**Core (the spine):**
- `core/types.py` — TurnNode gains `messages`; derived fields documented.
- `core/messages.py` — NEW: `Message` type + `render_exchange` + exchange segmentation.
- `core/graph.py` — `inject_messages` + `observe`; `inject` becomes the shim;
  `_generate_turn_summary` calls role-aware summarizer.

**Prompt sites (render via the new function, drop tool-agent wording):**
- `operations/summarization.py` (turn_summary, cluster summaries)
- `operations/retrieval/recency_gate.py`
- `operations/retrieval/turn_selector.py`
- `operations/retrieval/completeness.py`
- `operations/assembly.py`, `operations/reference.py`, `operations/retrieval/cluster_assign.py` (audit/render)

**Adapters (build messages instead of the positional shape):**
- `eval/appworld/agent.py` — code+output → `[user?, assistant(tool_calls=repl), tool(output)]`
- `eval/cosql/agent.py` — question+sql+rows → `[user(question), assistant(tool_calls=sql), tool(rows)]`
- `eval/taubench/agent.py` — **biggest win:** drop the per-call injects; hand the
  exchange's messages once, Syringe segments + builds the artifact tier.
- `eval/convmem/agent.py` — dialogue line → `[{role, content}]` (single-message
  exchange; no more fake empty `agent_response`).
- `eval/baselines.py` — same shim.

**Schema selection (the user-facing knob):**
- `core/config.py` — `SyringeConfig(schema=...)`? **OPEN QUESTION (see §7).**

**Tests:** `test_graph.py`, `test_cascade.py` touch the shape. The shim keeps them
green; add new tests for `inject_messages`, exchange segmentation, chained tool
calls, single-message exchanges, role-aware rendering.

## 6. Migration plan (keep 140 tests green at every step)

1. Add `core/messages.py` (`Message`, `render_exchange`, segmentation) — pure add, no break.
2. Add `inject_messages` + `observe`; reimplement `inject` as the shim on top. Run
   suite — all green (shim preserves behavior).
3. Switch prompt sites to `render_exchange` one at a time, suite green after each.
4. Migrate adapters to build messages (tau first — it benefits most). Suite green.
5. Add logging to the new stable interfaces (see §8).
6. Delete dead code paths once nothing calls the positional shape internally.

Each step is independently committable + reversible. No big-bang rewrite.

## 7. RESOLVED (approved a/a/a, 2026-06-20)

1. **Schema knob → (a) INFERRED.** No `schema=` parameter. User passes messages;
   Syringe infers the pattern per exchange (tool messages → artifact tier active;
   only user → single-message chat). Closed role vocab bounds it.
2. **Ingestion → (a) BOTH** `inject_messages(exchange)` and `observe(msg)` (buffer,
   flush a TurnNode at the next `user` message).
3. **System messages → (a) METADATA.** Stored once as session metadata, EXCLUDED
   from clustering/retrieval (so they can't pollute recall).

(Original options retained below for the record.)

## 7-orig. OPEN QUESTIONS (now resolved above)

1. **Schema knob form.** Two options:
   - (a) **Inferred (no knob):** user just passes messages; Syringe infers the
     pattern per exchange. Maximally generic, fewer footguns, most "library-like".
   - (b) **Declared enum:** `SyringeConfig(schema="user_assistant"|"user_assistant_tool"|...)`
     validates incoming messages against the declared pattern.
   *Recommendation: (a) inferred* — the closed role vocab already bounds it; an enum
   adds friction without safety the vocab doesn't already give. The "schema" becomes
   documentation of supported patterns, not a required parameter. (User said "open
   message list of available patterns" — (a) matches that best.) **Confirm?**

2. **Where does exchange segmentation live** — caller passes one exchange to
   `inject_messages` (simple, explicit), or Syringe buffers via `observe` and
   segments on `user` (convenient for streaming agents)? *Recommendation: support
   BOTH* — `inject_messages` for pre-segmented, `observe` for streams.

3. **System messages.** Where do `role=="system"` messages go? They're usually
   static (the agent's instructions), not memory. *Recommendation: store once as
   session metadata, exclude from per-exchange memory* (they'd pollute retrieval).
   **Confirm.**

## 8. Logging (the user's standing request, built ONCE here)

Per-method logging on baselines (langmem/mem0/llamaindex/resum/zep) across all
harnesses — deferred until now ON PURPOSE so it lands on the STABLE post-redesign
interfaces, not code that's about to move. Plan: a small `record/context` logging
wrapper (mirrors the syringe cascade trace) that each baseline adapter calls, so
every condition emits "what it stored / what it retrieved" to a `.log`. Exclude
full_history + sliding/recent (trivially transparent). Build in migration step 5.

## 9. Risk & sequencing

Re-architecting the most-tested core is real work (~1.5–2 days). The disciplined
order: **finish the current convmem diagnostic re-run FIRST** (summarizer fix +
MAX_TURNS=60) so we know whether Syringe wins at all *before* the re-arch — and so
the result tells us whether to prioritize the chat path or lean on the tool path
(Syringe's real strength). Then implement per §6.
