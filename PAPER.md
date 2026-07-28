# Syringe — Paper Source Material

> **Purpose of this document.** This is the *content brief* for the Syringe paper,
> written to be handed to an LLM (or co-author) as grounding context for drafting the
> full manuscript. Every architectural claim here is grounded in the actual codebase
> (see `ENGINEERING.md` for the implementation-level reference). Section order follows
> the target manuscript: Abstract → Introduction → Related Work → Syringe → Experimental
> Setup → Results → Ablation → Conclusion → References. Terminology used throughout —
> **inject** (write a completed turn into memory), **draw** (retrieve context for the
> incoming turn), **dose** (the budget-bounded context payload assembled from a draw) —
> is the framework's own vocabulary and should be preserved in the paper. The original
> submission-strategy notes (positioning table, reviewer rebuttals, timeline) are kept
> verbatim in the Appendix at the end.

**Working title:** *Syringe: Hierarchical Graph-Structured Memory for Tool-Augmented Multi-Turn Agent Sessions*
**Target:** AAAI (Main Technical Track), 7+1 pages + appendix.

---

## Abstract

*(Draft to write — the beats it must hit, in order:)*

- LLM agents increasingly operate over **long, multi-turn, tool-augmented sessions**, but
  their effective use of prior context **degrades with session length**: relevant
  information gets buried (lost-in-the-middle), truncated away (sliding windows), or
  compressed into lossy prose (summarization).
- Existing memory systems make one of three unsatisfying choices: **keep everything**
  (exceeds the context window, incurs context-rot), **summarize everything** (destroys the
  exact tool outputs and structured data an agent must reuse verbatim), or **fact-extract**
  (mem0/langmem-style — collapses tool results and agent artifacts into paraphrased text).
  None retain **raw tool outputs / agent artifacts under a token budget**, and none resolve
  **elliptical references** ("re-run the same query", "the other one") back to their source.
- We present **Syringe**, a **three-tier graph-structured session memory** — topical
  clusters (Tier 1), turn nodes (Tier 2), and raw artifact nodes (Tier 3) — with a
  write path (**inject**) that assigns each completed turn to a self-contained topical
  cluster via LLM-reasoned routing (not geometric centroids), resolves ellipsis to a
  canonical paraphrase, and wires reference edges; and a read path (**draw**) that routes
  the incoming query over cluster summaries, ranks within cluster, traverses reference
  links across clusters, and assembles a **budget-bounded dose**.
- By **anchoring retrieval to a small set of clusters**, Syringe keeps the context the
  agent sees *per turn* small and stable even as the session grows — the mechanism behind
  its flat accuracy-vs-length curve.
- Across **four harnesses** (CoSQL text-to-SQL, τ²-bench telecom tool-calling, CORAL
  conversational retrieval, and LoCoMo conversational QA) and **nine live
  memory baselines**, Syringe [RESULTS PLACEHOLDER: matches/exceeds the best baseline on
  task accuracy at a fraction of the prompt tokens; stays flat across interleaving and
  session length where truncation/summarization baselines collapse]. Ablations show all
  three tiers are individually necessary and, critically, **only work as a hierarchy**.

---

## 1. Introduction

### 1.1 The gap in existing memory systems

Agentic AI systems run **multi-turn, tool-augmented sessions**: the agent issues tool
calls, receives structured outputs (SQL result sets, API responses, device/line state,
DataFrames), and must **reuse those outputs many turns later** — often referring to them
elliptically ("do the same thing we did for Q3", "what about the other line?"). Two
degradations compound as the session grows:

1. **Behavioral / positional decay.** Even when information is technically *present* in a
   long context, the model's ability to *use* it drops — the "lost in the middle"
   phenomenon (Liu et al., 2023) and the broader "needle in the haystack" failure mode.
   Information stops influencing decisions once the window is long enough. *(Cite the ICLR
   long-context / multi-turn degradation line of work, and the Proactive-Memory
   "behavioral state decay" naming — info in context stops driving actions.)*
2. **Representation loss.** Systems that manage the window at all do so by **truncation**
   (sliding windows drop old turns wholesale) or **summarization** (compress history to
   prose). Summarization is the near-universal choice in current frameworks — and it
   **destroys exactly what a tool-using agent needs verbatim**: the structured tool
   response, the exact SQL, the numeric result. **Tool responses and agent artifacts are
   not retained as first-class objects anywhere** in the surveyed frameworks; they are
   collapsed to text or fact-triples.

Three further gaps motivate the design:

- **No token-budget discipline.** Most memory frameworks retrieve "relevant memories" with
  no hard **budget constraint** — they grow the prompt until the model or the framework's
  own defaults cut it off. There is no principled "spend ≤ B tokens, spend them on the most
  relevant items" contract. Syringe treats the budget as a first-class input to assembly.
- **No elliptical-reference resolution.** Real multi-turn dialogue is full of **elliptical
  references** — "the same thing", "the other one", "that query again". A raw window keeps
  them (but may have truncated the referent); a summarizer paraphrases them away; a
  fact-store never links them. None *resolve* the ellipsis to its source turn and re-inject
  the source verbatim.
- **Interleaving.** Real sessions **interleave** multiple threads — a user jumps between
  topics, and the referent of a callback sits many turns back behind unrelated content.
  This is the regime that breaks recency-based memory, and the one we deliberately stress.

### 1.2 Syringe, in brief

Syringe is a **three-tier graph** over a session:

- **Tier 1 — TopicCluster:** dynamic, LLM-reasoned semantic clusters, each with a rolling
  self-contained **summary** — the session's "table of contents".
- **Tier 2 — TurnNode:** one node per completed turn (a user exchange, or one agent step in
  the autonomous case), holding the messages, a self-contained **resolved paraphrase**,
  entities, and **reference edges** to related turns.
- **Tier 3 — ArtifactNode:** raw tool outputs / structured artifacts (SQL results,
  DataFrames, API JSON) with schema info, a compact representation, and lineage edges.

**The short-context claim.** Syringe **anchors retrieval to clusters**: the read path first
routes the incoming query to a *small number of clusters* (typically 1–2), then ranks turns
*within* those clusters and expands along reference links. This keeps the amount of memory
examined — and the amount injected into the prompt — **small and roughly constant per
turn**, independent of total session length. This is the structural reason Syringe's
accuracy stays flat while truncation/summarization baselines degrade.

**Vocabulary (used throughout, keep in the paper):**
- **inject** — write a completed turn into the graph (the offline write path).
- **draw** — retrieve the relevant subgraph for the incoming query (the online read path).
- **dose** — the budget-bounded context payload rendered from a draw and handed to the agent.

### 1.3 Contributions

1. **A three-tier hierarchical graph memory** (cluster / turn / artifact) with typed edges,
   in which the artifact tier **activates schema-driven**: it fires when `tool` messages are
   present and lies dormant on purely conversational data — the same framework runs on
   text-to-SQL, tool-calling, and conversational QA with **no domain hard-coding**. *(This
   dynamic tier activation is a framework-generality contribution, not just an
   engineering detail.)*
2. **LLM-reasoned self-contained clustering (v4).** We replace geometric centroid
   assignment — which collapses conversational data to 1–2 clusters — with a **single
   LLM call per turn** that jointly (a) assigns the turn to a cluster with *global*
   visibility over all cluster summaries, (b) **resolves ellipsis** to a self-contained
   paraphrase, and (c) extracts entities from the *resolved* text. This is robust to topic
   drift and near-empty/elliptical turns that geometry cannot handle.
3. **A first-class reference graph for long-distance and interleaved recall.** Reference
   edges (temporal adjacency, semantic top-M, entity overlap) are wired at inject and
   **traversed at draw**, providing the cross-cluster reach that recovers turn 5's artifact
   from a turn-40 callback — the bridge cluster routing alone cannot make.
4. **Budget-constrained dose assembly with multiple dose shapes.** A cascaded retrieval
   (cluster router → hybrid turn selector → adjacency/link expansion → relevance rank →
   completeness back-fill → Chain-of-Note reading) fills a **fixed token budget** with the
   most relevant items; the same draw can be projected into different **dose types** (raw
   role transcript, condensed prose, user-history-only) selected by the caller's *draw
   signature*.
5. **A unified, protocol-driven evaluation across four harnesses and nine live baselines**,
   with a **two-axis measurement** (downstream agent accuracy *and* memory-retrieval
   quality) and a first-class **observability layer** that captures every inject/draw as
   inspectable spans. Per-benchmark **protocols** (SQLProtocol, Tau2Protocol) adapt
   grounding to the domain without touching the core.

*(Contribution framing note: emphasize where each **baseline fails** and which Syringe layer
addresses it — truncation loses distant referents (fixed by reference links), summarization
loses artifacts (fixed by Tier 3), fact-stores lose provenance and temporal grounding
(fixed by resolved-text + reference graph), and none respect a budget (fixed by dose
assembly). This "each baseline fails at X, layer Y fixes it" mapping is the strongest
narrative spine.)*

---

## 2. Related Work

### 2.1 The landscape of agent memory

Frame memory along the axes the field uses, and place Syringe:

- **Cross-session / long-term / personalization memory** — remembering a *user* across
  *separate* conversations (Mem-PAL/H²Memory, Zep/Graphiti temporal KGs). Different axis
  from ours: we manage **within-session** state, not cross-session identity.
- **Episodic / experience / procedural memory** — remembering *how to do tasks* across
  trials (ReMe, AgentKB). Cross-trial learning, not within-session context.
- **Multi-session accumulation** — one memory kept alive across N sessions (the LongMemEval
  regime). We include this as an evaluation axis but it is not the artifact thesis.
- **Single-session / working memory** — managing the *current* session's growing context.
  **This is Syringe's target.** Contrast with:
  - **Full context** — keep everything. Fails on context length + lost-in-the-middle;
    impossible past the window; our oracle-ish baseline (`full_history`).
  - **Sliding window** — keep the last *k* exchanges (`sliding_window_k3`) or a token-budget
    tail (`recent_history`). Cannot see past the window; drops distant referents.

### 2.2 The nine baselines (what each does, and its failure mode)

*(These are the live baselines; describe each and pre-state where it breaks — this doubles
as the setup for Results.)*

| Baseline | Mechanism | Where it fails |
|---|---|---|
| `full_history` | Concatenate all turns (verbatim) | Context overflow; lost-in-the-middle; no budget |
| `recent_history` | Token-budget tail | Distant referents truncated out |
| `sliding_window_k3` | Last-k exchanges (fixed count) | Same, harder cutoff |
| `resum` | Budget-triggered full-history compress + hard reset (ReSum, Alg. 1) | Summary loses exact data; reset drops history |
| `langmem` | Running summary + verbatim recent (real `langmem` pkg) | Summarization = artifact loss |
| `llamaindex` | FIFO buffer + fact-extraction memory block | Facts are lossy paraphrase; no artifact tier |
| `mem0` | LLM fact-extraction → vector store (Qdrant) | Stores rewritten facts, not raw turns; temporal corruption; no provenance |
| `amem` | Agentic memory via note-linking (A-Mem) | Conversation-only; no artifacts; note-linking ≈ our reference edges but text-only |
| `zep` | Graphiti temporal knowledge graph (Kuzu) | Cross-session KG; entity/fact extraction, not raw artifacts; heavy per-turn cost |

### 2.3 How Syringe differs

- **First-class raw artifacts (Tier 3).** No surveyed framework has a first-class
  representation for structured tool outputs; all reduce them to text/facts/entities. Mem0's
  docs even *name* "working memory (tool outputs)" while still fact-extracting to lossy
  prose.
- **LLM-reasoned clustering over geometric.** vs. centroid/vector approaches that degenerate
  on conversational data.
- **Budget as a first-class contract** vs. unbounded "retrieve relevant memories".
- **Reference-link traversal** (borrowed-and-extended from A-Mem's linking) applied across
  *clusters* and over *artifacts*, not just conversational notes.
- **Domain-general via schema-driven tier activation + per-benchmark protocols**, run on
  tool-calling *and* conversational benchmarks with one core.

*(Prior-work table to keep from the strategy notes in the Appendix: HiAgent (subgoal
chunking), MemTool (tool *definitions* not outputs), ReMe/AgentKB (cross-trial), Mem-PAL
(cross-session), MemGPT/Letta (agent-controlled paging — cited, not baselined), Proactive
Memory Agent (Wu et al. 2026 — orthogonal "when to inject" policy; cite for
behavioral-state-decay naming and their selective-vs-full-bank ablation which mirrors our
budget-trim-vs-dump finding).)*

---

## 3. Syringe

*(This is the core §. Ground everything in `ENGINEERING.md`. Structure: architecture →
inject → draw → dose → LLM-call accounting.)*

### 3.1 Architecture: three tiers, typed edges

**Nodes.**
- **TopicCluster (Tier 1):** `cluster_id, topic_summary, centroid, turn_ids[], entity_set,
  merge_count, last_updated`. The rolling summary is the routing surface.
- **TurnNode (Tier 2):** `turn_id, messages[] (source of truth), user_query (+embedding),
  tool_calls[], artifact_ids[], agent_response, turn_summary, resolved_text, cluster_id,
  entities[], keyphrases[], enriched_key_embedding, references[], prev/next_turn_id`.
- **ArtifactNode (Tier 3):** `artifact_id, turn_id, artifact_type, raw_content,
  compact_repr, schema_info, derived_from[]`.

**Edges (designed to maximize recall).**
- **Linked-list spine:** `prev/next_turn_id` — temporal adjacency.
- **Cluster membership:** turn ↔ cluster.
- **Reference edges** (`TurnNode.references`): semantic top-M (cosine on enriched
  embeddings, above `reference_link_threshold=0.5`, up to `reference_link_m=3`) + entity
  overlap. **These cross cluster boundaries** — the long-distance / interleaving bridge.
- **Artifact lineage** (`derived_from`): artifact → source turn / parent artifacts.

**Schema-driven tier activation.** Tier 3 fires only when `tool` messages are present in a
turn; on purely conversational data (LoCoMo/LongMemEval) it is dormant and Syringe runs as a
two-tier system. This dynamic behavior is what makes the framework generalize across
benchmarks without per-domain code. *(Discuss: when the artifact node fires vs. not, and why
that generality matters for the paper's "one framework, four harnesses" claim.)*

### 3.2 inject — writing a completed turn

*(Fires AFTER the agent finishes the full turn — offline, no user waiting.)*

**Stage A — Assign + Resolve + NER (one LLM call/turn).**
Input: all cluster summaries + per-cluster turn counts; the previous `k_prev_turns=6` turns
(raw text, tagged with cluster IDs); the current turn. Output (structured `StageADecision`):
- `decision`: `join <cluster_id>` | `new`,
- `resolved_text`: **self-contained paraphrase** ("do the same thing" → "re-ran the Q3
  revenue SQL query") — becomes the node's canonical text and the embed target,
- `entities`: NER on the **resolved** text (no greeting noise).

One call does assignment, **elliptical-reference resolution**, and entity extraction, each
made accurate by the previous-k-turns context. Hallucination guard: `join` to a
non-existent cluster degrades to `new`.

*Why LLM-reasoned, not geometric:* a running-mean centroid drifts to a generic "casual
conversation" vector after ~10 turns and stops discriminating, collapsing the session to
1–2 clusters. Global-visibility LLM routing keeps clusters **self-contained by construction**
— which is *why* no merge/split/decompose machinery is needed (removed entirely in v4).

**Stage B — Cluster resummarization (one LLM call, affected cluster only).**
- *Incremental* (most turns): `old_summary + resolved_text → new_summary`.
- *Periodic full re-read* every `resummary_full_interval=8` turns or on crossing a size
  boundary (`15/30/50`): re-read the cluster's turns **compacted** (turn summaries, not raw
  tool bodies) → rewrite from scratch. This is the **anti-drift** correction that stops the
  summary going mega-broad.

**Reference-link wiring (deterministic, no LLM).** For the new turn: prev/next adjacency;
top-`M=3` prior turns above cosine `0.5`; prior turns sharing ≥1 entity. Optional
sub-turn/fact-level links for buried, weakly-worded references.

**When to write formulas / the algorithm (for the manuscript):**
- Cluster-assignment as **Algorithm 1** (the Stage A decision + degrade-to-new guard).
- Reference wiring as **Algorithm 2** (the three signals + thresholds).
- Enriched embedding: `enriched_key_embedding = embed(resolved_text ⊕ facts ⊕ entities)`.
- Resummary cadence: full re-read at `t ≡ 0 (mod 8)` or `|cluster| ∈ {15,30,50}`.
*(Config knobs to cite verbatim: `k_prev_turns=6`, `resummary_full_interval=8`,
`resummary_full_boundaries=(15,30,50)`, `reference_link_m=3`,
`reference_link_threshold=0.5`, `cluster_scaling_prefilter=False`.)*

**Design rationale to expand:** why one fused call (assign+resolve+NER) instead of three;
why resolved_text (not raw) is the embed/render target; how the artifact node's dynamic
firing keeps the framework general; the plumbed-but-off scaling pre-filter (top-K cluster
shortlist before the LLM call) for 500-turn sessions.

### 3.3 draw — retrieving context for the incoming turn

*(Fires when a new user turn arrives, BEFORE it is ingested. The query itself can be
elliptical, so draw reuses the resolution primitive. Mirrors the write path.)*

- **Step 1 — Query resolution (lite LLM):** incoming query + previous `k` turns →
  `resolved_query` + `query_entities`.
- **Step 2 — Cluster routing (LLM, global view):** read all cluster summaries +
  `resolved_query` → pick relevant cluster(s) with reasoning. Fallback: embedding-nearest
  `cluster_router_fallback_k=2` clusters (favors recall) if the router returns nothing;
  always union the nearest `router_top_n_clusters=2` as a thread-scatter backstop.
- **Step 3 — Within-cluster turn ranking:** score turns by **top-k-mean of
  length-normalized per-turn cosine** (`resolved_query` vs each turn's `resolved_text`
  embedding) **+ NER overlap** (`ner_overlap_weight=0.25`). Top-k-mean is drift-robust
  (one strongly-relevant turn surfaces the cluster; irrelevant turns don't dilute);
  length-normalization stops a 4-word elliptical turn dominating or tanking.
- **Step 4 — Reference-link expansion:** walk reference edges `link_traversal_hops=1` from
  selected turns — **the cross-cluster reach that recovers turn 5 from turn 40**, which
  Stage A (previous-k-turns only) never sees.
- **Step 5 — Assemble + Chain-of-Note reading:** budget assembly + CoN layer.

**Also in the cascade (keep for recall):** Layer-0 recent seeding (always include last
`always_include_recent_k=4` turns, no LLM gate); query enrichment with last
`query_enrich_recent_k=2` turns for the *embedding* only (clean query kept for LLM prompts);
hybrid turn selector (`0.65` dense + `0.35` BM25, `hybrid_keep_threshold=0.15`); relevance
re-sort so CoN doesn't read the gold turn last; CoN turn cap (`con_top_k=12`).

**Token-minimization mechanism (the efficiency story):** because Step 2 anchors to 1–2
clusters and Step 3 ranks *within* them, the number of candidate turns considered — and
injected — is bounded and roughly constant regardless of session length. The budget cascade
then spends ≤ B tokens on the highest-relevance items. This is *why* Syringe reaches high
accuracy at a small, flat token cost.

*(**Algorithm 3**: the budget-constrained assembly cascade — cluster route → hybrid select →
adjacency/link expand → relevance rank → completeness back-fill → CoN, filling ≤ budget.)*

### 3.4 dose — assembling the budget-bounded payload

`draw()` runs the retrieval cascade once and renders the resulting `Memory` into a **dose**.
The **dose shape is selected by the caller's draw signature** — the same underlying draw,
several projections (one retrieval, several shapes; all pydantic models):

- **Default `Dose`** — budget-bounded rendered text blob (the standard agent context).
- **`draw_roles → RoleTranscript`** — faithful **OpenAI-role reconstruction**
  (`user`/`assistant`/`tool`), **no LLM, no condensation** — for native tool-calling agents
  that need threaded `tool_call_id`s.
- **`draw_summary → DrawSummary`** — one plain-text paragraph compressing all three layers
  (user + assistant + tool) via one `generate()` call; provenance (`covered_turn_ids`) kept
  alongside.
- **`draw_user_history → UserHistory`** — **past USER queries only** (never
  assistant/tool), grounded verbatim from `TurnNode.messages`, with one LLM call producing a
  condensed prose summary (the provenance list is *built by us*, never hallucinated by the
  LLM).

**Budget assembly:** items are added in cascade-relevance order until `context_budget` is
spent; recent-k turns are always seeded. All projections degrade gracefully (LLM failure →
deterministic fallback, never raise).

### 3.5 LLM usage per phase (table to include)

*(Assemble the final numbers from the code — model tier per site + call count per phase.
Skeleton:)*

| Phase | LLM tier | Calls |
|---|---|---|
| inject — Stage A (assign + resolve + NER) | reasoning | 1 / turn |
| inject — Stage B (resummarize affected cluster) | summary | 1 / turn (incremental); 1 full re-read every 8 turns / boundary |
| draw — Step 1 query resolution | summary (lite) | 1 / draw |
| draw — Step 2 cluster routing | reasoning | 1 / draw |
| dose — `draw_summary` / `draw_user_history` | summary | 1 / call (only if that projection used) |
| within-cluster ranking, reference expansion, budget assembly | — (embeddings + graph ops) | 0 |

*(Report the summary vs reasoning model used at each site — see the LLM registry in
`ENGINEERING.md` / `syringe/llm/registry.py` — and the per-turn total: ~2 LLM calls/inject
and ~2 LLM calls/draw in the default path, plus optional dose-projection calls.)*

---

## 4. Experimental Setup

### 4.1 Datasets and why

- **CoSQL** (text-to-SQL, conversational) — *native* (short authored dialogues, control) and
  **CoSQL-Long** (interleaved same-DB dialogues + non-leaking callback turns; the callback's
  source turn sits many turns back). Exercises **elliptical callbacks** and exact-SQL reuse.
  Metric: execution accuracy; callback-only accuracy; recall@k by callback distance.
- **τ²-bench (telecom)** — real dual-control (agent + user simulator) **tool-calling** with
  long troubleshooting chains; state-diagnostic domain scored on resulting env state.
  Exercises the **artifact / tool tier**. Metric: task-success reward (pass@1).
- **CORAL** — conversational **retrieval** (recall@k / MRR) under **native vs. interleaved**
  (group-size 1 vs 4) regimes. Isolates retrieval quality from answer generation.
- **LoCoMo** — conversational multi-session QA, the field's de-facto memory yardstick
  (cross-session, no tools — Tier 3 dormant). Metrics: LLM-judge accuracy, token-F1,
  recall@k, and a **per-question-type** breakdown (single-hop / multi-hop / temporal /
  open-domain / adversarial). The per-type split is **not optional here**: the adversarial
  class is scored correct by abstaining, so overall accuracy alone cannot distinguish a
  working memory from one that has failed closed (§5.4).

*(LongMemEval was planned as a fifth harness and is **dropped**: only five baselines ran
and Syringe never did, so there is no comparison to report. Do not cite it in the paper.)*

### 4.2 What we measure (two axes)

- **Axis 1 — downstream agent accuracy** (the task metric: exec accuracy / task reward /
  judge / F1). *This is the primary, end-to-end signal — it depends directly on whether the
  right past context was retrieved, since the agent's next action/answer is conditioned on
  the assembled dose.*
- **Axis 2 — memory-retrieval quality** (recall@k / MRR against **golden context**: did the
  gold-evidence turns/sessions appear in the drawn context). Isolates memory quality from
  the reader LLM.

Report **avg prompt tokens** alongside for the efficiency argument.

### 4.3 Harness + agent setup

- **Harness contract** (binding for every adapter): one turn = one user exchange (or one
  agent step for autonomous REPL agents); **eager ingestion** (a completed exchange is
  injected immediately — never gate on window overflow, or recall measures window luck);
  **draw once per turn before acting**; **dedup at read time** (verbatim-window turns passed
  to `draw(exclude_turn_ids)`). The captured sequence is `I0 D0 I1 D1 …`.
- **Agent is held fixed; only the context manager varies** (Syringe vs each baseline) — so
  differences are attributable to memory, not the agent. This is why *agent execution
  depends directly on past context*: the next SQL / tool-call / answer is conditioned on the
  assembled dose, so memory quality propagates straight into the task metric.
- **Models per harness/agent** *(fill from the ledger; current runs)*: CoSQL SQL-agent =
  `gpt-5.4-nano`; τ² agent + user simulator = `gpt-5.4-mini`; convmem answer/judge agent =
  `gpt-5.4-mini`, framework baselines' internal model = `gpt-5.4-nano`; embeddings =
  OpenAI. Syringe's summary / reasoning tiers per the registry.
- **Few-shot prompting:** *(document the few-shot exemplars used in each agent's
  answer / SQL / tool prompt — pull the exact prompts from each `eval/<harness>/agent.py`.)*
- **Protocols:** `SQLProtocol` (typed query-entity keying + elliptical-callback resolution
  for CoSQL) and `Tau2Protocol` (telecom-aware: ground on the line-under-diagnosis, extract
  attribute→value state from tool JSON) adapt grounding per domain without touching the
  core.

### 4.4 Interleaving — why, and how

Real conversations **interleave** threads: a user weaves between topics, so a callback's
referent sits behind unrelated content. We construct interleaved regimes deliberately —
**CoSQL-Long** (round-robin same-DB dialogues), **CORAL group-size 4**, **convmem
interleave mode** — because this is the regime that **breaks recency-based memory** and
**directly stresses selective recall under topic interference**. It also reflects how real
multi-topic sessions actually unfold. The **interference delta** (interleave − stack/native)
isolates collapse-from-interference vs. collapse-from-length.

### 4.5 Dataset subsets / caveats (state honestly)

*(These are real methodological points from the runs — include them, they pre-empt reviewers.)*
- *(LongMemEval setup retained for reference only — this harness was dropped, see §4.1:
  N=20 stratified across all 6 question types; MAX_TURNS=600; budget 16K.)*
- **LoCoMo:** MAX_TURNS governs how much of the ~646-turn samples is ingested; at small
  MAX_TURNS the deep-sitting evidence is truncated out, which **depresses absolute** numbers
  — report the regime explicitly and read baselines **relatively** unless run at the
  evidence-retaining setting (MAX_TURNS≈500 ≈ 99% retention).
- **CORAL:** the answer passage is always in the fully-indexed corpus; truncation shapes the
  *query*, not the answer — so no evidence-truncation confound.
- **Terms:** *golden context* (gold-evidence turns/sessions), *recall@k*, *MRR*,
  *callback distance*, *interference delta*.

### 4.6 Observability

An in-house tracing layer captures **every inject and draw as inspectable spans**
(`agent_exchange`, cluster / route / retrieve / draw spans) in a durable store, with a
coverage validator and a UI. This makes every reported number **auditable to the per-turn
retrieval that produced it** — used both for debugging and for the appendix's qualitative
traces.

---

## 5. Results

*Final runs, four benchmarks, ten conditions each. Tables and figures are generated by
`notebooks/aaai_evals/A1_paper_results.ipynb` into `results/paper/` (`T*.tex`, `F*.pdf`).
Every CORAL number is recomputed from per-turn `details` through one shared function
rather than read from the runner's aggregate — see §5.3. LongMemEval (B5) is **dropped**:
only five baselines ran and Syringe never did, so there is no comparison to report.*

**Headline (T0).** Syringe places 1st of 10 on both tool-calling benchmarks and 4th of 10
on conversational QA once abstention credit is removed (§5.4); 3rd of 11 on native
retrieval, with the interleaved-retrieval cell pending a re-run (§5.3). Two of the six
cells below are losses and are written as such.

| benchmark | Syringe | rank |
|---|---|---|
| CoSQL long (interference) | 0.5056 | **1 / 10** |
| CoSQL native (control) | 0.5568 | 8 / 10 |
| τ²-telecom reward | 0.2675 | **1 / 10** |
| LoCoMo judge (N=6), overall | 0.4271 | 3 / 10 |
| LoCoMo, **substantive types only** | 0.3180 | 4 / 10 |
| CORAL recall@10, native | 0.7150 | 3 / 11 |
| CORAL recall@10, interleaved | *pending re-run* | — |

### 5.1 CoSQL (B1) — exec accuracy, native + long
[T1_cosql, F4_cosql]. The cleanest result in the paper, because it is a matched pair:
`native` is the control (no interleaving) and `long` the interference regime, same
databases and same agent.

Syringe is **1st on long (0.5056)**, ahead of full_history (0.4688) and mem0 (0.4653),
while sitting **8th on native (0.5568)** in a field spanning 0.5055–0.5790. The control
showing *no* advantage is what makes the long result meaningful rather than a general
capability gap.

The sharper statement is the delta: Syringe pays the **smallest interference cost of any
condition, −0.051**, against −0.094 (full_history), −0.117 (langmem), −0.149
(llamaindex) and −0.153 (sliding_window_k3). Every method starts within 0.03 of the
others on native and fans out under interference; Syringe fans out least. That is the
paper's thesis in one figure.

### 5.2 τ²-bench telecom (B3) — task-success reward
[T3_tau2]. Syringe is **1st of 10 at avg_reward 0.2675**, ahead of recent_history
(0.2544), A-Mem and ReSum (0.2281), full_history (0.2193), down to LangMem (0.1053).
All 114 tasks scored, no infrastructure errors.

This result is **conditional on a protocol fix** and should be reported with it. An
earlier run scored 0.193 (9th of 10). Failure analysis showed the losses concentrated on
`toggle_roaming`/`enable_roaming` — the single most-missed expected action — and traced
the cause to `Tau2Protocol` extracting `(attribute → value)` state only from JSON tool
output, while telecom's entire diagnostic surface (`check_network_status`,
`check_apn_settings`, `check_app_permissions`, the toggle confirmations) returns
human-readable text. The scored facts were therefore never retained as first-class state.
Adding a plain-text extractor moved the benchmark 0.193 → 0.2675, 9th → 1st. The
mechanism is specific and auditable; the write-up should say so plainly rather than
present 0.2675 as an out-of-the-box number.

**Benchmark-fit caveat, retained even though the result is now favourable.** τ²-telecom
tasks are single continuous sessions (~53 messages, one customer and line under diagnosis
throughout). There is no *cross-session* retrieval pressure here, so this measures
within-conversation tool-state tracking rather than the interleaved-session regime the
thesis targets. It is a genuine win for the artifact tier — the exact device/line state
survives to the corrective-action turn where baselines have summarised it away — but it
is a tool-calling win, not evidence for hierarchical cross-session memory. B1-long and
CORAL carry that claim.

### 5.3 CORAL (B4) — recall@k / MRR, native vs interleaved
[T4_coral, F2_coral_interference]. **Native (group-size 1):** Syringe reaches recall@10
0.7150 / MRR 0.5538, 3rd of 11 — but the top five (ReSum 0.5628, LlamaIndex 0.5557,
Syringe 0.5538, A-Mem 0.5520, Mem0 0.5437) span 0.019 on n=381 and the ordering inverts
on recall@10. This is a **parity cluster, not a ranking**; report it as "matches
purpose-built memory frameworks," and note Syringe clears the oracle standalone rewrite
(gold_rewrite, 0.5237).

**Interleaved (group-size 4): pending a re-run, and the reason is worth reporting.** The
interference effect on the baselines is dramatic and sound — full_history falls
0.582 → 0.125 and recent_window 0.582 → 0.080 in recall@10, while the memory frameworks
degrade gracefully to ~0.45–0.47. But the Syringe cell failed an integrity check: its
stored recall reproduces exactly as **binary hit@k** while all ten baselines reproduce as
**fractional recall@k** (`|gold ∩ top_k| / |gold|`). The two coincide only when every
turn has one gold passage; 47% of these turns have more (mean 2.39), so binary inflated
that cell from a like-for-like 0.364 to a reported 0.566, and its MRR did not reproduce
either. The tell was recall@20 = 0.951 — the only recall value in the matrix that *rose*
under interference. The current runner has a single, fractional scoring path, so the row
did not come from the code as it stands; provenance is under investigation and the
condition is being re-run.

Methodologically this motivates the analysis notebook's standing rule: **recompute every
metric from per-turn records through one shared function**, never trust a stored
aggregate. MRR uses `rank` (present on every row); recall is restricted to turns where
every condition stored a complete top-10, so no condition is scored on thinner evidence
than its rivals.

### 5.4 LoCoMo (B2) — conversational QA
[T2_locomo, T2b_locomo_by_type, F1_locomo_scaling]. **The overall accuracy column is
misleading on this benchmark and must not be reported alone.** LoCoMo tags each question
`single_hop / multi_hop / temporal / open_domain / adversarial`, where *adversarial* items
are unanswerable and are scored correct by declining to answer. A condition that has lost
its memory entirely still scores ~0.24 overall by abstaining on everything.

That is not hypothetical — it is four of the nine baselines at N=6:

| condition | single_hop | multi_hop | temporal | open_domain | adversarial | overall | **substantive** |
|---|---|---|---|---|---|---|---|
| Mem0 | 0.757 | 0.500 | 0.568 | 0.385 | 0.149 | 0.513 | **0.552** |
| A-Mem | 0.600 | 0.281 | 0.595 | 0.308 | 0.255 | 0.447 | **0.446** |
| full_history | 0.486 | 0.188 | 0.459 | 0.231 | 0.149 | 0.337 | **0.341** |
| **Syringe** | 0.543 | 0.219 | 0.432 | 0.077 | 0.489 | 0.427 | **0.318** |
| sliding_window_k3 | 0.700 | 0.062 | 0.243 | 0.154 | 0.234 | 0.367 | **0.290** |
| Zep | 0.486 | 0.156 | 0.324 | 0.154 | 0.489 | 0.382 | **0.280** |
| ReSum | 0.029 | 0.000 | 0.027 | 0.000 | 0.915 | 0.231 | **0.014** |
| recent_history | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.236 | **0.000** |
| LlamaIndex | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.236 | **0.000** |
| LangMem | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.236 | **0.000** |

*substantive* = mean of the four answerable types. recent_history, LlamaIndex and LangMem
answer **nothing** correctly at N=6 and score 47/199 purely from abstention; ReSum is
effectively the same. Their overall figures are artifacts and should be reported as
degenerate, not as competitive baselines.

**Where this leaves Syringe: 4th on substantive accuracy (0.318), not 3rd.** Its overall
0.427 is materially abstention-assisted (adversarial 0.489, second-highest among
non-degenerate conditions). Mem0 leads substantively by a wide margin (0.552) on fewer
tokens, and full_history also beats Syringe substantively (0.341) despite a lower overall.
Syringe's weakest type by far is `open_domain` (0.077 vs Mem0's 0.385). **This is a loss on
LoCoMo and the paper should say so.**

What survives scrutiny is the *shape*, measured on substantive accuracy where abstention
cannot flatter anyone. Syringe is nearly flat in N (0.343 → 0.325 → 0.318, −0.025) while
the truncation baselines collapse: full_history 0.564 → 0.341 (−0.223) and
sliding_window_k3 0.666 → 0.290 (−0.376), both starting *above* Syringe at N=1 and ending
below it at N=6. So the interference-resistance claim holds against context truncation and
is worth making. It does not hold as a claim of superiority over fact-store memories —
Mem0 is both flatter and better. Report the crossover, not a win.

### 5.5 Cross-cutting analyses
- **Interference cost, not absolute accuracy, is the through-line.** On the two matched
  control/interference pairs, Syringe pays the smallest cost on CoSQL (−0.051, best of 10)
  and a small one on LoCoMo (−0.035); truncation baselines pay 3–5×. Lead with the paired
  design — it is what separates a memory claim from a capability claim.
- **Token efficiency — scoped honestly.** Syringe dominates the truncation baselines
  (0.4271 at 3.4K vs 0.3370 at 132K). It does **not** dominate the fact-store frameworks:
  Mem0 reaches 0.5134 on 581 tokens. The correct claim is "accuracy of a full-context
  method at ~2% of its context," not "most efficient method."
- **Tool-calling and conversational are different stories.** 1st on both tool-calling
  benchmarks (τ² 0.2675, CoSQL-long 0.5056); 3rd on conversational QA. Claim the former
  and report the latter.
- **Plug-and-play:** one core plus thin protocols runs all four harnesses; the artifact
  tier activates only where tools exist. τ² §5.2 is the evidence that the protocol layer
  is load-bearing — a 0.07 reward swing from a single extractor.
- **Failure-category analysis:** map the memory operation each baseline fails at (distant
  reference, artifact reuse, temporal grounding, multi-hop synthesis) to the Syringe tier
  that addresses it. Keep the **open synthesis gap** — multi-turn aggregation with no
  single gold turn — stated plainly.

---

## 6. Ablation Study

*(Ablation arms exist as config flags — `use_clustering`, `use_reference_links`,
`extract_metadata`, budget on/off, `always_include_recent_k`, `rerank`, CoN on/off.)*

- **w/o Tier 1 (clustering):** retrieval loses its anchor → considers all turns → worse
  precision and token blow-up on topic-revisiting queries.
- **w/o Tier 3 (artifacts):** hallucination on tool-dependent turns (LLM fabricates data).
- **w/o reference links:** fails long-distance / interleaved references (turn 40 → turn 5).
- **w/o entity overlap:** misses references phrased differently.
- **w/o budget:** less efficient, wastes tokens on irrelevant summaries.
- **w/o recency window:** hurts tool-calling agents (loops without recent tool messages).
- **w/o CoN reading:** buried gold turns / context overload.

**The hierarchy argument (the key ablation narrative).** Draw the comparison to prior work
that uses **each layer as a standalone**: clustering-only (topic memory), linking-only
(A-Mem), summarization-only (langmem / resum), fact-store-only (mem0). Show empirically that
**each alone is insufficient** and that the three tiers are **required together, as a
hierarchy** — clustering bounds the search, reference links provide cross-cluster reach,
artifacts preserve exact data; removing any one re-introduces a specific baseline's failure
mode. *(Deeply analyze: for each removed layer, which baseline's curve Syringe collapses
back toward — this ties the ablation to the baseline comparison and proves non-redundancy.)*

---

## 7. Conclusion

*(Draft to write:)* Syringe shows that **within-session** memory for tool-augmented agents
needs *structure*, not just compression: a small anchored set of topical clusters bounds
what the agent sees, reference links recover distant and interleaved referents, and a
first-class artifact tier preserves the exact tool outputs summarizers destroy — all under a
token budget. The result is memory that **stays flat as sessions grow** across both
tool-calling and conversational regimes, at a fraction of the prompt tokens. Limitations:
multi-hop synthesis (aggregation with no single gold turn) remains open; scaling clustering
to 1000+-turn sessions (the plumbed pre-filter) is future work.

---

## References

*(To assemble. Must-cite, grouped:)*
- **Long-context degradation:** Lost in the Middle (Liu et al., 2023); needle-in-haystack /
  context-rot literature; the ICLR long-context / multi-turn-degradation paper the intro
  leans on *(insert exact cite)*.
- **Working / hierarchical memory:** HiAgent; MemTool; MemGPT/Letta.
- **Cross-trial / procedural:** ReMe; AgentKB.
- **Cross-session / personalization:** Mem-PAL / H²Memory; Zep/Graphiti.
- **Agent memory frameworks (baselines):** LangMem; A-Mem (Xu et al., 2025); Mem0;
  LlamaIndex Memory; ReSum.
- **Intervention-policy memory:** Proactive Memory Agent (Wu et al., Meta AI, 2026).
- **Reading layer:** Chain-of-Note (LongMemEval §5.5).
- **Benchmarks:** CoSQL; τ-bench / τ²-bench; CORAL; LoCoMo; LongMemEval; AppWorld.

---

### Appendix pointers
Adapter details; full prompt templates + few-shot exemplars per harness; protocol
specifications (SQLProtocol, Tau2Protocol); per-benchmark full tables + per-question-type
breakdowns; cluster visualizations; hyperparameter table (all `SyringeConfig` knobs); the
observability trace format and example inject / draw spans. See `ENGINEERING.md` for the
implementation-level reference behind every claim in §3.

---
---

# Appendix A — Original submission-strategy notes (verbatim, retained)

> Kept from the prior version of this file for the positioning table, reviewer rebuttals,
> and timeline. Superseded by the prose brief above for structure, but the content here is
> still the source for the related-work table and reviewer-concern preparation.

## Prior Work — Must Cite & Beat

| Work | Claim | Our delta |
|---|---|---|
| **HiAgent** (Hu 2024) | Subgoal-based hierarchical working memory | Clustering > subgoal decomp for free-form sessions; artifact tier |
| **MemTool** (Lumer 2025) | Tool-definition memory | We manage tool *outputs*, complementary |
| **ReMe** (Cao 2025) | Cross-trial procedural memory; SOTA on AppWorld | Different scope (cross-trial vs within-session); cite, beat on AppWorld |
| **Mem-PAL / H²Memory** (Huang 2026) | Cross-session personalization hierarchy | Different hierarchy axis (temporal/user-trait vs functional/artifact) |
| **LangMem** (2025) | Episodic memory from dialogue | Baseline we beat |
| **A-Mem** (Xu 2025) | Agentic memory via linking | Borrows link-traversal idea; must run as baseline or cite explicitly |
| **LlamaIndex Memory** | In-session block memory (closest design) | Blocks store text; our tiers store tool-output artifacts |
| **Mem0** | Fact-extraction structured store | Names "working memory (tool outputs)" but still fact-extracts to lossy prose |
| **Graphiti/Zep** | Temporal knowledge graph | Cross-session; baselines on convmem only |
| **MemGPT/Letta** | Agent-controlled paging | Cited only — Postgres-bound, not a fair baseline |
| **Proactive Memory Agent** (Wu et al., Meta AI, arXiv:2607.08716, Jul 2026) | Memory as *intervention policy*: a second agent maintains a structured bank (status/knowledge/procedural) and decides WHEN to inject a reminder vs stay silent; +8.3pp Terminal-Bench 2.0, +6.8pp τ²-Bench | Orthogonal axis: they decide *when* text-reminders enter the loop; we decide *what* enters under a token budget, with first-class structured tool outputs (their bank is text-only — the artifact gap remains). Cite for: (a) "behavioral state decay" naming — info present in context stops influencing decisions — which motivates our selective-dose-vs-full-context claim; (b) their ablation showing passive full-bank exposure < selective injection (mirrors our budget-trim vs dump-everything); (c) their Mem0 baseline protocol (vector+BM25 top-10). Note they evaluate on τ²-Bench (dual-control successor to τ-bench). |

**Key finding from baseline survey:** No surveyed framework has a first-class representation
for structured tool outputs (SQL result sets, DataFrames, code output). All treat memory as
text/facts/entities. This is the gap Syringe fills — and Mem0's docs even *name* "working
memory (tool outputs)" while still fact-extracting it to lossy prose.

## Anticipated Reviewer Concerns

**"Just engineering?"** → Formal problem formulation, three algorithms, novel benchmark,
ablation proving each component necessary. Core insight (structured artifacts ≠ text
dialogue) is a conceptual contribution backed empirically.

**"Just use a longer context window?"** → Full Context is a baseline. Even with unlimited
context, performance degrades (Lost in the Middle, Context Rot). We show Syringe at 8K
outperforms Full Context at 15K.

**"Benchmark is synthetic?"** → Hybrid LLM+human pipeline, plus AppWorld and τ-bench for
external validity. Synthetic is a strength: controlled variation of session length,
reference distance, domain.

**"How does it scale to 1000+ turns?"** → Cluster anchoring keeps per-turn context bounded;
fixed budget regardless of session length. The plumbed-but-off scaling pre-filter (top-K
cluster shortlist before the Stage-A / router LLM call) is the 1000+-turn path.

**"Overlap with A-Mem?"** → We borrow link-traversal; our contribution: schema-driven tiers
+ artifact activation for tool agents (A-Mem is conversation-only), hybrid+threshold
retrieval, domain-general across tool + conversational benchmarks.

## Two-Axis Measurement / Ablation Variants / Key Metrics (reference lists)

- **Axis 1:** LLM-judge (0/1) + F1 (partial match). **Axis 2:** recall@k / MRR.
- **Ablation variants:** w/o clustering; w/o artifacts; w/o reference detection; w/o entity
  overlap; w/o budget; w/o recency window; w/o cluster maintenance; w/o CoN.
- **Metrics:** context recall/precision; task completion (exec acc / pass@1 / reward); F1 +
  judge; recall@k; avg prompt tokens; hallucination rate.
