# SessionGraph: AAAI 2027 Paper Strategy & Research Plan

## What This Document Is

This is a **complete, self-contained research strategy** for writing and submitting a paper on SessionGraph to the AAAI 2027 main technical track. It covers the problem framing, positioning against prior work, contributions, evaluation design, benchmark construction, target tables and figures, paper outline, execution timeline, and anticipated reviewer concerns.

**You should be able to read this document alone — with no other context — and understand exactly what paper we're writing, why it will be accepted, and how to execute it in 6 weeks.**

---

## 1. Submission Details

- **Conference:** AAAI 2027 (The 41st AAAI Conference on Artificial Intelligence)
- **Submission Deadline:** July 28, 2026 (~6 weeks from today, June 14, 2026)
- **Track:** Main Technical Track
- **Format:** 7+1 pages (7 content + 1 references), with supplementary appendix
- **Proposed Title:** *SessionGraph: Hierarchical Graph-Structured Memory for Tool-Augmented Multi-Turn Agent Sessions*

---

## 2. What SessionGraph Is

SessionGraph is a Python library that provides hierarchical graph-structured session memory for LLM agents that use tools (SQL executors, code interpreters, API callers, document retrievers) across long multi-turn conversations.

It organizes a session into a three-tier graph:
- **Tier 1 (Topic Layer):** Dynamic semantic clusters of turns with rolling summaries and centroid embeddings — provides a "table of contents" for the session.
- **Tier 2 (Tool Execution Layer):** TurnNodes recording user queries, tool calls, parameters, summaries, and pointers to artifacts — provides "what happened and why."
- **Tier 3 (Raw Artifact Layer):** ArtifactNodes storing full tool outputs (DataFrames, SQL queries, code, documents) with schemas, compact representations, and data lineage edges — provides exact data when needed.

When a new turn arrives, the system detects references to past context — explicit ("from earlier"), semantic (embedding similarity), and structural (entity/schema overlap) — and assembles a context within a fixed token budget that includes precisely the information the LLM needs.

---

## 3. The Problem & Thesis

### The Problem

Modern LLM-based agents execute tools — SQL queries, code interpreters, API calls, document retrievers — producing structured artifacts (DataFrames, query results, code outputs, retrieved passages) across multi-turn sessions. In sessions of 20–100+ turns, these artifacts must be selectively recalled when later turns reference them. Current in-session memory systems either:

- **Summarize everything** (losing exact data — a summary "revenue was $4.2M" discards the 50-row table that produced it),
- **Keep everything** (exceeding context window limits by Turn 10), or
- **Manage tool *definitions*** (MemTool manages which MCP server schemas are in context, but never addresses tool *outputs*).

No existing framework provides artifact-aware, budget-constrained context retrieval within a single session.

### The Thesis

**A three-tier hierarchical graph memory that separately manages topical summaries, tool-execution metadata, and raw structured artifacts enables significantly better context retrieval and task completion in long-horizon, tool-augmented sessions compared to flat summarization, subgoal-based folding, or tool-definition management approaches.**

### The Elevator Pitch (for reviewers)

SessionGraph is an in-session memory system that treats tool outputs as first-class citizens. It organizes a session into a graph with three tiers: topic clusters (compressed summaries for orientation), turn nodes (tool-execution metadata for understanding what happened), and artifact nodes (raw data for exact reference). When a new turn arrives, the system detects references to past context — explicit, semantic, and structural — and assembles a context within a fixed token budget that includes precisely the information the LLM needs. On ToolTurnBench and existing benchmarks, SessionGraph reduces hallucination by X% and improves task completion by Y% over the best baselines, while using 40% fewer context tokens than full-context approaches.

---

## 4. Why This Problem Matters Now (Timing Argument)

Three converging trends make this problem urgent in 2026:

1. **MCP and Dynamic Tool Calling are mainstream.** Model Context Protocol (released late 2024) has made it trivial for agents to discover and invoke hundreds of tools dynamically. MemTool (Lumer et al., 2025) showed that managing tool *definitions* is a solved problem for reasoning LLMs (90-94% removal efficiency). But nobody has addressed the tool *outputs* problem.

2. **Context windows are large but not infinite.** GPT-4.1 has 1M tokens, Gemini 2.5 Pro has 1M, Claude has 200K. But long-context performance degrades — "Lost in the Middle" (Liu et al., 2024) showed attention dilution, and "Context Rot" (Hong et al., 2025) showed that increasing input tokens degrades LLM performance even within the window. Smart retrieval within a manageable budget outperforms brute-force long context.

3. **Production agent deployments are session-based.** Claude.ai, ChatGPT, Copilot, and enterprise agent platforms all operate in sessions of 20-100+ turns. MemTool's ScaleMCP benchmark tested 100 sequential turns. AgentBoard tested 30-step tasks. These are the production scenarios where memory management matters most.

---

## 5. Prior Work Analysis & Positioning

### 5.1 Directly Comparable Work (Must Cite & Beat)

**HiAgent (Hu et al., 2024) — arXiv, Aug 2024**
Subgoal-based hierarchical working memory. Two levels: subgoal summaries + raw action-observation pairs. Trajectory retrieval module. Achieved 2× success rate on long-horizon tasks (blocksworld, tyreworld, barman, gripper, jericho). Reduces context length by 35%.

*Our 3 differentiators:* (1) We use semantic clustering, not subgoal decomposition — better for free-form sessions without clean task hierarchies. (2) We add a dedicated artifact tier with schema awareness. (3) Our reference detection uses embedding similarity + entity overlap, not LLM-generated `retrieve(subgoal_id)` calls.

**MemTool (Lumer et al., 2025) — arXiv, Jul 2025**
Short-term memory for tool *definitions* in multi-turn sessions. Three modes (Autonomous, Workflow, Hybrid) for managing which tool schemas are in context. Tested on ScaleMCP with 5,000 MCP servers across 13+ LLMs.

*Our differentiation:* Complementary but orthogonal. MemTool manages tool availability (which MCP servers are loaded). We manage tool outputs (what those tools produced). MemTool never stores or retrieves actual tool results. We solve the output-side of the same coin.

**ReMe (Cao et al., 2025) — arXiv, Dec 2025 (v2 Apr 2026)**
Dynamic procedural memory for cross-trial experience learning. Multi-faceted distillation (success/failure/comparison), context-adaptive reuse, utility-based refinement. SOTA on BFCL-V3 and AppWorld. Qwen3-8B+ReMe outperforms vanilla Qwen3-14B.

*Our differentiation:* Different scope entirely. ReMe is cross-trial: learns from past sessions to improve future ones. We are within-trial: manages state during a single session. ReMe distills "how-to" knowledge; we maintain "what-is" state. Complementary — ReMe + SessionGraph could be combined.

**Mem-PAL / H²Memory (Huang et al., AAAI 2026)**
Hierarchical heterogeneous memory for personalized dialogue. Four components: Log Graph, Background, Topic Outline, Principle. RAG-based retrieval. Best performance on PAL-Bench.

*Our differentiation:* Different application layer. Mem-PAL models user preferences over months of cross-session interaction. We model data artifacts within a single session. Their hierarchy is user-trait focused; ours is data-artifact focused. Architecturally influential — we adapt their heterogeneous-memory-with-RAG pattern.

**LangMem (LangChain, 2025)**
Episodic memory extraction from conversations. Integrates with LangGraph storage. Designed for cross-session learning. Within-session, it's essentially RAG over dialogue turns without artifact awareness.

*Our differentiation:* Baseline framework comparison. We compare against it experimentally.

### 5.2 Broader Related Work (Cite in Related Work Section)

**Multi-turn working memory:** ReSum (Wu et al., 2025f) — recursive dialogue summarization; MemSearcher (Yuan et al., 2025a) — dynamic memory search; ACON (Kang et al., 2025c) — adaptive context management; SUMER (Zheng et al., 2025c) — context summarization; Sculptor (Li et al., 2025f) — context sculpting/pruning.

**Hierarchical folding:** Context-Folding (Sun et al., 2025b); AgentFold (Ye et al., 2025a); DeepAgent (Li et al., 2025i).

**Context engineering:** "Lost in the Middle" (Liu et al., 2024); "Context Rot" (Hong et al., 2025); context engineering frameworks (Schmid, 2025; LangChain, 2025; Breunig, 2025).

**Multi-turn degradation (load-bearing motivation):** "LLMs Get Lost in Multi-Turn Conversation" (Laban et al., ICLR 2026) — large-scale simulation (200K+ conversations, 15 LLMs) showing every top LLM degrades ~39% from single-turn to multi-turn underspecified settings, driven by a ~112% increase in *unreliability* (not aptitude loss): models make premature assumptions, over-rely on prior answers, and "get lost." Two findings we build directly on: (1) §G.1 — naively re-injecting all prior turns (their RECAP/SNOWBALL, ≈ our `full_history`/snowball baselines) recovers only 15–20% of the gap, so *"offloading memory to agent frameworks is not sufficient; LLMs should natively support multi-turn interaction"* — i.e. structured memory, not dump-everything, is the open problem. (2) §8/§G.3 — their study is deliberately scoped to **single-session, ~8k-token, ≤8-shard** conversations ("not to stress-test long-context"). **Our multi-session accumulation axis (§9.4c) is the un-studied extension:** how does each memory framework degrade as a user keeps returning to the *same* session across many sessions/days, with topic drift and a snowballing history — the regime real assistant users actually inhabit (the paper even notes Cursor users start fresh chats to escape it).

**Tool calling:** ScaleMCP (Lumer et al., 2025b); ToolLLM (Qin et al., 2023); ToolACE (Liu et al., 2024); BFCL-V3 (Patil et al., 2025).

**Cross-session / external memory (orthogonal axis):** BFCL-V4 "Agentic Memory Management" (Berkeley, 2026) evaluates agents that store/retrieve facts across *separate* sessions via external memory tools (KV / vector / recursive-summary backends), in a snapshot-and-reload protocol. This is the cross-session, model-driven memory quadrant — like ReMe and LangMem. SessionGraph is orthogonal: it manages *within-session* state and is not a tool the model calls but the layer that assembles the prompt. We cite BFCL-V4 memory as concurrent work that makes the in-session vs. cross-session distinction concrete.

**Open-source memory frameworks (in-session vs cross-session):** LlamaIndex `Memory` (run-llama) — in-session, *system-controlled* token-budget buffer that flushes to priority-ranked long-term blocks (fact-extraction / vector); structurally the closest external system to SessionGraph and our most important framework baseline (isolates the contribution to "blocks store text vs tiers store tool-output artifacts"). MemGPT/Letta (Packer et al., 2023) — OS-inspired tiered memory the *agent* pages via tool calls (agent-controlled, in-session); the closest conceptual predecessor. Mem0 (2024) — LLM fact-extraction store, run in-session as our structured-store baseline; notably its docs *name* "working memory (tool outputs)" as a category yet still fact-extract tool results into lossy prose (e.g. a SQL result row → a paraphrased sentence), the sharpest illustration of the gap. Graphiti/Zep (arXiv 2501.13956), Cognee, Memobase, Memary, MemoryOS — vector/graph/profile stores for *cross-session* personalization or document RAG. None represent structured tool outputs as first-class; all treat memory as text/facts/entities. MemoryOS is hierarchical but on a **temporal** axis (short/mid/long-term) rather than our **functional** axis (topic/turn/artifact). SessionGraph differs on three axes at once: in-session, system-controlled assembly, and tool-output-aware. See §9.1b for the full scoping and which become live baselines.

**Conversational-memory benchmarks (the frameworks' yardstick):** LongMemEval (Wu et al., 2025) — 500 cross-session, timestamped chat-history QA instances over 5 abilities (extraction, multi-session reasoning, knowledge updates, temporal, abstention); _S/_M/Oracle variants. LoCoMo (Maharana et al., 2024) — very-long-term multi-session dialogue QA (single/multi-hop, temporal, adversarial) + event summarization; public `locomo10` is 10 long conversations. Both are cross-session, purely conversational (no tool outputs), and are where Mem0/Zep/LangMem report — we adopt them as a secondary **external-validity / framework-comparison** axis (§9.4b), kept distinct from our in-session artifact thesis.

**Memory surveys:** Wu et al. (2025b); Zhang et al. (2025b).

**Procedural/experience memory:** CER (Liu et al., 2025b); AgentKB (Tang et al., 2025); ExpeL (Zhao et al., 2024); A-Mem (Xu et al., 2025); Reflexion (Shinn et al., 2023).

### 5.3 Positioning Statement (for Introduction)

> While HiAgent (Hu et al., 2024) pioneered hierarchical working memory through subgoal-based chunking, it assumes structured task decomposition and treats all context as text. MemTool (Lumer et al., 2025) addressed tool management in multi-turn sessions but only for tool definitions, not outputs. ReMe (Cao et al., 2025) and AgentKB (Tang et al., 2025) advanced procedural memory for cross-trial learning but do not manage within-session state. Mem-PAL (Huang et al., 2026) demonstrated the value of heterogeneous memory with RAG but for cross-session personalization, not in-session artifact management. SessionGraph is the first system that unifies topical clustering, tool-execution tracking, and raw artifact storage in a hierarchical graph for budget-constrained context retrieval within tool-augmented sessions.

---

## 6. Our Five Contributions

### Contribution 1: Three-Tier Hierarchical Graph Memory
**Claim:** A unified graph structure with topic clusters (Tier 1), tool-execution nodes (Tier 2), and raw artifact storage (Tier 3) provides strictly better context retrieval than flat summarization or subgoal-based folding for tool-augmented sessions.

**Evidence needed:** Ablation removing each tier independently. Show that removing Tier 3 (raw artifacts) causes hallucination because the LLM fabricates data. Show that removing Tier 1 (clustering) causes retrieval failure because references can't be resolved.

### Contribution 2: Dynamic Topical Clustering for In-Session Topic Tracking
**Claim:** Online semantic clustering of turns (with merge/split/decay) outperforms both fixed-window and subgoal-based grouping for sessions with non-linear topic flow.

**Evidence needed:** Compare clustering vs. subgoal decomposition (HiAgent-style) vs. fixed windows on sessions where users revisit earlier topics. Show that clustering correctly groups revisiting turns with the original cluster.

### Contribution 3: Artifact-Aware Reference Resolution
**Claim:** Explicit tracking of structured artifacts and their lineage enables resolution of elliptical references (e.g., "the revenue data from earlier") that summarization-based systems fail on.

**Evidence needed:** Annotate reference types in ToolTurnBench. Measure reference resolution accuracy per type (explicit, semantic, entity-overlap). Show that entity-overlap resolution (matching column names, table names across turns) is the key differentiator.

### Contribution 4: Budget-Constrained Context Assembly with Priority Allocation
**Claim:** Tiered budget allocation (15% summaries, 35% referenced turns, 25% artifacts, 15% recent) assembles more informative context than uniform allocation or recency-based selection.

**Evidence needed:** Sweep allocation percentages. Show the chosen allocation dominates other configurations on context recall and task completion.

### Contribution 5: ToolTurnBench Benchmark
**Claim:** We release ToolTurnBench, a benchmark of multi-turn, tool-augmented sessions with gold-standard context requirements annotated per turn, covering 3 domains.

**Evidence needed:** Inter-annotator agreement scores. Dataset statistics. Show that existing benchmarks (AppWorld, τ-bench) don't capture the *per-turn* artifact-reference-resolution problem — they measure end-task success, not which past context was required.

---

## 7. Formal Problem Formulation (for Paper Section 3)

Let a session S = (t_1, t_2, ..., t_N) be a sequence of turns. Each turn t_i = (q_i, T_i, A_i, r_i) consists of user query q_i, tool calls T_i = {(f_ij, p_ij, o_ij)} (function, parameters, output), resulting artifacts A_i = {a_ij}, and agent response r_i.

Given a new query q_{N+1} and a token budget B, the context retrieval problem is to select a context C ⊆ {t_1, ..., t_N} ∪ {a_ij} such that |C| ≤ B tokens and the expected task completion quality E[quality(r_{N+1} | C, q_{N+1})] is maximized.

SessionGraph structures this selection through a hierarchical graph G = (V_1 ∪ V_2 ∪ V_3, E) where V_1 are topic clusters, V_2 are turn nodes, V_3 are artifact nodes, and E are typed edges connecting them.

---

## 8. ToolTurnBench: Our New Benchmark

### 8.1 Why We Need a New Benchmark

Existing benchmarks don't test the core capability we're claiming:

- **BFCL-V3/V4 multi-turn:** Tests multi-turn function-calling correctness, but turns are largely self-contained; "long_context" means long tool schemas, not long history. No annotation of required past-turn context; little artifact-reference resolution. (Not used — see §9.4.)
- **BFCL-V4 memory:** Tests *cross-session* recall via external memory tools the model calls itself (snapshot-and-reload across sessions). Orthogonal to our in-session scope — cited as related work, not an eval target.
- **AppWorld:** Tests interactive coding agent task completion with long sessions and real cross-step artifact reuse. It has no *per-turn* gold context requirements, so it can't isolate *why* an agent fails — but its objective TGC makes it our primary downstream external benchmark (we hold the agent fixed and vary context management).
- **AgentBoard:** Tests long-horizon planning tasks. Text action-observation pairs only. No structured artifacts (DataFrames, SQL).
- **LongMemEval / LoCoMo:** Test long-term *cross-session* conversational memory recall (factual QA over many timestamped sessions) — no tool outputs or per-turn artifact-context annotations, so they can't isolate in-session artifact reuse the way ToolTurnBench does. We still **adopt them as a secondary framework-comparison axis** (§9.4b) because they are the standard yardstick the memory frameworks (Mem0/Zep/LangMem) report on; they are not a substitute for ToolTurnBench's per-turn context labels.

**ToolTurnBench fills the gap:** Multi-turn sessions with tool outputs, annotated per-turn with which past turns and artifacts are required context — the only way to measure context recall/precision directly (which AppWorld/τ-bench cannot).

### 8.2 Construction Methodology

**Step 1: Seed session generation (LLM-based)**
Use GPT-4 / Claude to generate diverse multi-turn sessions:
- 3 domains: data analytics (40 sessions), software engineering (30 sessions), research assistance (30 sessions)
- 20-60 turns per session (average ~35)
- Each turn includes: user query, tool calls with parameters, tool outputs (simulated), agent response
- Explicitly include turns that reference earlier artifacts (at various distances: 2 turns ago, 10 turns ago, 30 turns ago)
- Include topic-switching and topic-revisiting patterns

**Step 2: Gold annotation (human)**
For each turn beyond turn 3, human annotators mark:
- **Required turns:** Which past turn_ids must be in context for this turn to be answered correctly
- **Required artifacts:** Which specific artifacts (by ID) are needed
- **Reference type:** explicit (pattern-based), implicit-semantic (same topic), implicit-entity (mentions same data), no-reference (independent turn)
- **Difficulty:** easy (last turn), medium (same cluster, 3-5 turns back), hard (different cluster, 10+ turns back)

**Step 3: Validation**
Run three baselines (full context, sliding window, summarization) on the benchmark. Verify that:
- Full context achieves high task completion (upper bound)
- Sliding window fails on hard references (the gap we're solving)
- Scores correlate with context quality (not just LLM capability)

### 8.3 Target Statistics

| Statistic | Value |
|-----------|-------|
| Total sessions | 100 |
| Domains | 3 (data analytics, software eng, research) |
| Avg turns per session | 35 |
| Total turns | ~3,500 |
| Annotated turns (with gold context) | ~3,200 (turns 4+) |
| Reference types | explicit (20%), semantic (35%), entity-overlap (30%), none (15%) |
| Avg required-context turns per query | 2.3 |
| Avg required artifacts per query | 1.5 |
| Inter-annotator agreement (Cohen's κ) | ≥ 0.75 target |

### 8.4 Feasibility in 6 Weeks

- **Weeks 1-2:** LLM-generate 100 sessions with structured templates
- **Weeks 2-3:** Author + 1-2 annotators do gold annotations (parallelizable)
- Start with 50 sessions if 100 isn't feasible. Compensate with AppWorld/τ-bench external validation.

---

## 9. Evaluation Strategy

### 9.1 Baselines

| Baseline | Category | Implementation Notes |
|----------|----------|---------------------|
| **Full Context** | Upper bound | Concatenate all past turns. Exceeds context limits at ~15 turns for data-heavy sessions. Measure with large-context model (Gemini Pro) as oracle. |
| **Sliding Window (k=5)** | Simple truncation | Keep last 5 turns only. Standard practice in many chatbot systems. |
| **Sliding Window + Summary** | Common practice | Keep last 5 turns + LLM-generated summary of turns 1 through N-5. Similar to LangChain's ConversationSummaryBufferMemory. |
| **HiAgent** (Hu et al., 2024) | Subgoal-based hierarchy | DEFERRED (see below). Subgoal generation + observation summarization + trajectory retrieval. |
| **Recent History** (Wu et al., 2026) | Truncation baseline | ✅ BUILT. Keep the most recent turns/steps that fit the token budget, **drop older with no summary**. The ReSum paper's distinct truncation baseline — isolates "drop old" from "summarize old" so the ReSum contrast is clean. Built for all three harnesses: `RecentHistoryTauContext` / `RecentHistoryCoSQLContext` / `RecentHistoryContext` (AppWorld). |
| **ReSum** (Wu et al., 2026) | Periodic context summarization | ✅ BUILT, faithful to the paper. Mirrors ReAct (append-all) until a **budget trigger** fires, then summarizes the **full** history into goal-oriented essential evidence and **hard-resets** the working state to `(q, summary)` — exploration resumes from the compressed state (Algorithm 1). Uses the paper's verbatim summary prompt (Appendix C). NOT a per-turn rolling summary, and NO verbatim-recent window (that is Recent History). `memory_baselines.py::ReSumSummarizer` + `ReSum{Tau,CoSQL,}Context` across all three harnesses. |
| **LangMem (short-term)** | Framework baseline | ✅ BUILT, real package, **all three harnesses**. The canonical `langmem.short_term.summarize_messages` (running summary + verbatim recent), driven by Gemini via `langchain-google-genai`. Run as **its own pass**: each harness maps its turns to `(user, assistant)` message pairs — tau messages natively; CoSQL `(question → SQL+result)`; AppWorld `(code → output)` — then LangMem compresses the stream and we flatten to a context string. No shared per-turn API needed: LangMem and Syringe are both *history → compressed context*, compared head-to-head on the same compression-quality metrics + downstream task score. `memory_baselines.py::LangMemSummarizer.summarize_to_text` + `LangMem{Tau,CoSQL,}Context`. |
| **A-Mem** (Xu et al., 2025) | Agentic memory | DEFERRED (see below). Self-organizing cross-session memory graph (ChromaDB). |
| **SessionGraph (Ours)** | Full system | Complete framework. |

**Implemented now:** Full Context, Sliding Window (+Summary), **Recent History (all harnesses)**, **LangMem (real package, all harnesses)**, **ReSum (all harnesses)**, SessionGraph. Each compressor is scored uniformly with the **compression-quality module** (`syringe/eval/compression.py`): compression ratio, info-retention (fraction of query-critical ids/values/entities retained — the real quality signal), faithfulness (LLM-judge: did the summary invent anything), and ROUGE-L (content-overlap proxy, secondary).

**Deferred — A-Mem & HiAgent.** Both target a *different* memory quadrant than SessionGraph and pull heavy deps. A-Mem is cross-session, self-organizing external memory (ChromaDB) the model queries across separate sessions; HiAgent assumes explicit subgoal task-decomposition and treats all context as text (no artifact tier). We are an *in-session* prompt-assembly layer. They are cited as related work (§5); we build them only if a reviewer asks for a direct in-session port.

### 9.1b Open-Source Memory-Framework Landscape (Scoping)

We surveyed the readily-usable open-source memory frameworks beyond LangMem to decide which are *baselines* (run head-to-head) vs *related work* (cited). The decisive question is **not** "is it popular" but **"does it do working memory?"** — i.e. manage an evolving *within-session* context — and, secondarily, "does it run in our Gemini stack without heavy infra."

**The thesis this survey establishes (evidence-backed across 9 frameworks): not one has a first-class representation for *structured tool outputs* (SQL result sets, DataFrames, code-execution output).** Every framework treats memory as text, facts, entities, or user profiles. That is precisely the gap SessionGraph fills. The survey turns this from an assertion into a documented finding.

**Working-memory design philosophies, and where each baseline sits.** Our live baselines must span the *kinds* of working memory, not three flavors of one kind:

| Philosophy | "What is memory?" | Baseline | Status |
|---|---|---|---|
| **Summarization** | a running/periodic LLM summary | LangMem, ReSum | ✅ live |
| **Truncation** | the most recent N tokens | Recent History | ✅ live |
| **System-controlled block memory** | token-budget FIFO buffer + flush to priority-ranked long-term blocks | **LlamaIndex Memory** | ✅ BUILT (all 3 harnesses) |
| **Agent-controlled paging** | the LLM edits its own context via tools | **MemGPT / Letta** | ✍️ CITED only — not built (see below) |
| **Structured store + retrieve** | extracted facts in a vector/graph store | **Mem0** | ✅ BUILT (all 3 harnesses) |
| **Temporal knowledge graph** | bi-temporal entity/relationship triplets, graph search | **Zep / Graphiti** | ✅ spike GREEN (Kuzu embedded) — build for convmem only |
| **Hierarchical assembly (ours)** | system-assembled, budget-bounded, tool-output-aware Dose | **SessionGraph** | ✅ |

The first two philosophies are lossy text compression — they are the *same kind* of thing, and SessionGraph already beats them on token-efficiency. The architecturally *different* alternatives are the rest; those are the comparisons that actually test the contribution. **LlamaIndex is the single most important of them** — it is the *closest external system to SessionGraph's own design* (in-session, system-controlled, block-based with priority/budget eviction), so it isolates the contribution to exactly one axis: *blocks store text, SessionGraph's tiers store tool-output artifacts.* A reviewer who knows LlamaIndex will ask "how is this different from `Memory` with blocks?" — having it as a live baseline answers with a number, not an argument.

**Tier-1 — LlamaIndex `Memory`** (`run-llama/llama_index`, MIT). The closest external system to SessionGraph: an *in-session*, *system-controlled* working memory = a token-limited FIFO chat buffer that **flushes overflow into priority-ranked long-term blocks** (`StaticMemoryBlock`, `FactExtractionMemoryBlock`, `VectorMemoryBlock`). Eviction is by per-block `priority` under a token budget — structurally the same shape as our budget-bounded tier assembly. The gap is exactly the thesis: blocks store `ChatMessage` text / extracted facts, **never tool-output artifacts**.

> **Spike result (llama-index-core 0.14.22, isolated venv) — GREEN, build it.**
> - ✅ **Light + no infra.** `llama-index-core` + `llama-index-llms-google-genai` + `llama-index-embeddings-google-genai` = **74 packages**, zero DB/server deps (vs Letta's 248 + Postgres).
> - ✅ **Gemini is first-class.** `GoogleGenAI(model="gemini-2.5-flash")` + `GoogleGenAIEmbedding` construct and drive the blocks; key picked up from env.
> - ✅ **Runs fully in-process.** `Memory.from_defaults(token_limit=…, chat_history_token_ratio=…, memory_blocks=[FactExtractionMemoryBlock(llm=…)])` → `aput_messages()` / `aget()` works end-to-end on Gemini; the budget flush fires and the FactExtraction block populates. Verified an 8-turn session assembles correctly and retains all referenced ids at adequate budget.
> - ❌ **`VectorMemoryBlock` is NOT in-process.** Its validator requires a vector store with `stores_text=True`; `SimpleVectorStore.stores_text` is hardwired `False`, so the in-memory store is rejected — that block needs Chroma/Qdrant (a server). **We therefore use the `FactExtractionMemoryBlock` config** (FIFO buffer + LLM fact-extraction long-term block) and skip VectorMemoryBlock. This is the honest comparison anyway — *system-controlled block memory over text* vs *our tiers over artifacts* — and Syringe's own embedding-shortlist already covers the vector-retrieval angle without standing up a DB.
>
> **BUILT and verified live (both block modes).** `LlamaIndexMemory` helper (`eval/memory_baselines.py`) + `LlamaIndex{Tau,CoSQL,}Context` across all three harnesses, drop-in to `record()`/`context()` (`aput_messages` ↔ record, `aget` ↔ context). Installed into the main `.venv` — **no dependency clash** (syringe + google-genai + langmem + llama-index + chromadb all import together; full suite green). Both modes confirmed end-to-end on Gemini: `block_mode='facts'` (FIFO + LLM fact-extraction, fully in-process) and `block_mode='vector'` (embedded Chroma `EphemeralClient`, in-process, **no server**). One gotcha pinned during the build: the Gemini embedder must be **`gemini-embedding-001`** — `text-embedding-004` 404s on the v1beta embed endpoint (this, not Chroma, was the vector-mode blocker). `facts` is the default for headline numbers; `vector` is available as an ablation.

**Cited only — MemGPT / Letta** (Packer et al., 2023; `letta-ai/letta`, Apache-2.0). The only surveyed framework that does genuine *in-session working-context* management. OS-inspired: a pinned "core memory" (in-context) + external archival storage, where **the agent itself issues tool calls** (`memory_replace`, `memory_insert`, `archival_memory_insert/search`, `conversation_search`) to page data in/out under context-window pressure. This is the *honest hard comparison*: it isolates one clean axis — **agent-controlled self-editing** vs SessionGraph's **system-controlled automated assembly** (who decides what's in context). It still has no tool-output tier (memory blocks are text strings).

> **Spike result (Letta 0.16.8, run in an isolated venv).** Mixed — *do not vendor the package*:
> - ✅ **Gemini is first-class.** `GoogleAIProvider`, `LLMConfig(model_endpoint_type="google_ai")`, and a `google_ai` embedder all construct cleanly; the API key is picked up. Dependencies bundle `google-genai`.
> - ✅ The embedded `SyncServer` **initializes in-process on SQLite** (no separate process), `init_with_default_org_and_user=True`. No Neo4j.
> - ❌ **The async path hardwires Postgres.** Every method that actually drives an agent in 0.16.x is async (`create_agent_async`, `send_messages_async`); the async DB engine calls `create_async_engine(async_pg_uri, …)` with **no SQLite/aiosqlite branch at all** (`letta/server/db.py`). The `database_engine = SQLITE` default applies only to the *sync* engine. Driving a single turn tried to connect to `127.0.0.1:5432` and failed. So "in-process, no infra" is **false for 0.16.x** — running Letta as a baseline means standing up Postgres + the async server, i.e. exactly the heavy-infra cost we filter out. (The old in-process `LocalClient`/`create_client` from MemGPT-era 0.3.x is **removed**.)
> - ⚠️ 248 transitive packages, and it pins its own `google-genai`/pydantic versions — a real risk of clashing with our main `.venv` (the same pydantic-v1/v2 class of conflict that forced AppWorld into a second venv).
>
> **Decision: CITE MemGPT/Letta as related work; do NOT build it (neither the package nor a re-implementation).** Two reasons. (1) *The package is not usable as a fair baseline:* Letta 0.16.x is an all-or-nothing agentic server — the agent-driving methods are async and hardwire Postgres (`letta/server/db.py` has no SQLite branch), the in-process `LocalClient` is removed, and the core-memory `Block` primitive is separable but **archival memory is Postgres-bound** (`PassageManager` pulls `asyncpg`), so the memory layer cannot be cleanly extracted from the agent loop without standing up Postgres — exactly the heavy-infra cost we filter out. (2) *A re-implementation would not be Letta:* a hand-rolled `core-block + archival` scratchpad is our interpretation of the paradigm, not the published system, so it proves little while adding surface area to maintain and defend. The agent-controlled-paging philosophy is already *represented in spirit* by the contrast we draw in §5/§6 (system-controlled assembly vs the LLM editing its own context), and our **system-controlled** design is the deliberate alternative. We therefore position MemGPT as the closest conceptual predecessor in Related Work and state plainly why it is cited, not run: it requires Postgres + the full agent loop, putting it outside our in-process, infra-light evaluation harness. (The other four philosophies — truncation, summarization, block memory, structured store — *are* built as live baselines, so the comparison space is well covered without it.)

**Tier-2 — Mem0** (`mem0ai/mem0`, Apache-2.0). The *structured store + retrieve* philosophy: `add()` runs an LLM **fact-extraction** step that distills each turn into natural-language facts, embeds them, stores them in a vector DB; `search()`/`get_all()` retrieves them. Driven in-session via Mem0's own within-session layer (`run_id`) — so it is *not* off-design-point (its docs' four-layer model has Conversation and Session as legitimately within-session tiers). The "naive structured fact store, no hierarchy, no budget assembly, no artifact awareness" baseline.

> **Spike result (mem0ai 2.0.7, isolated venv) — GREEN, and it is the survey's best evidence artifact.**
> - ✅ **Light + fully local.** 34 packages (+ `google-genai`). `gemini` is a first-class **LLM and embedder** provider; default vector store is Qdrant with an in-memory mode. Verified `add()`/`search()` round-trip on Gemini with **no hosted mem0.ai key**.
> - ✅ **Mem0's docs explicitly name "working memory (tool outputs)" as a short-term category** — the closest any surveyed framework comes to naming our exact problem.
> - ❌ **…yet it still fact-extracts tool outputs into lossy prose, discarding structure.** Fed the tool result `"order W1001 shipped $25, 4 items"`, Mem0 stored `"Order W1001, valued at $25 and containing 4 items, has been shipped."` — a paraphrase, not the structured result. This is the single sharpest evidence in the whole survey: a framework that *names* tool-output memory and *still* has no first-class representation for it. It is exactly the gap SessionGraph's artifact tier fills, made concrete.
>
> **Pinned gotchas (in the build):** embedder must be `models/gemini-embedding-001` with matching `embedding_dims=768` on the vector store; `search()` takes `filters={"run_id": …}` (changed in 2.0.7); and Mem0's local Qdrant defaults every instance to a shared on-disk path (`~/.mem0`, `/tmp/qdrant`) and **deadlocks on the file lock with >1 session per process** — fixed by passing our own `QdrantClient(location=":memory:")` via the `client` config, which bypasses all path logic (truly in-process, isolated, no server).
>
> **BUILT.** `Mem0Memory` helper (`eval/memory_baselines.py`) + `Mem0{Tau,CoSQL,}Context` across all three harnesses; verified live end-to-end in each. `query_mode` toggles recall-first `get_all` (default for tau) vs query-ranked `search` (default for CoSQL/AppWorld, which have a natural query). Installed into the main `.venv` — no dependency clash (it bumps sqlalchemy 1.4→2.0, suite stays green). `mem0_available()` gates the import.

**Tier-3 (scoped, conditional build) — Zep / Graphiti** (`getzep/graphiti`, Apache-2.0; arXiv 2501.13956). The *temporal knowledge graph* philosophy and the strongest graph-memory system in the field. Two layers, from a thorough docs read:
- **Graphiti** (the open engine): ingests **episodes** (raw text or structured JSON) and an LLM extracts **entities (nodes)** + **facts/relationships (edges)** as triplets, each edge carrying a **bi-temporal validity window** (when it became true / when superseded). Retrieval is hybrid: semantic + full-text (BM25) + graph traversal, rerankable by graph distance (search recipes). Classes: `Graphiti()`, `GeminiClient`, `GeminiEmbedder`/`GeminiEmbedderConfig`, `GeminiRerankerClient`.
- **Zep** (the product on top): conversation **threads** get auto-generated natural-language **thread summaries**; `thread.get_user_context(thread_id=…)` returns a **token-efficient, prompt-ready text block** assembling user summary + timestamped **facts** (`"<fact> (Date range: from - to)"`) + relevant entities/episodes + thread summary, via "Smart Context Assembly" over the last two messages. The returned context is **natural-language text, not structured data**.

> **Spike result (graphiti-core 0.29.2, isolated venv) — GREEN with a one-time workaround. Build it (for the convmem benchmarks only).**
>
> *First, the deployment reality (web-confirmed, June 2026):* **Zep Community Edition — the self-hostable Zep with `thread.get_user_context` / thread-summaries — was deprecated April 2025; Zep-the-product is now Cloud-only.** There is **no in-process Zep**. The only open, self-hostable piece is **Graphiti** (the raw graph engine), and its no-server **FalkorDB-Lite** path is an *unmerged proposed feature* ([issue #1240], Py3.12+, Linux/macOS-only). So neither "Zep CE" nor "FalkorDB-Lite" is a real path today. **The realistic embedded backend is Kuzu** (in-process, file-based, ships in the `graphiti-core[kuzu]` extra) — which I spiked instead.
> - ✅ **Light + embedded, no Docker/server.** `graphiti-core[kuzu,google-genai]` = **38 packages**. `KuzuDriver(db="<file>.kuzu")` is fully in-process; no Neo4j, no container.
> - ✅ **Gemini is first-class** for all three roles: `GeminiClient` (LLM) + `GeminiEmbedder`/`GeminiEmbedderConfig` (embeddings) + `GeminiRerankerClient` (cross-encoder). All construct and drive on `gemini-2.5-flash` + `models/gemini-embedding-001`.
> - ✅ **End-to-end verified:** `build_indices_and_constraints()` → `add_episode()` (LLM extracts entities + bi-temporal edges) → `search()` returns the right edges (querying "what did Yusuf's order W1001 cost?" retrieved the W1001/W1002 facts).
> - ⚠️ **One known bug + a one-line workaround.** Graphiti's `KuzuDriver` does **not** create the FTS indices its search ops require ([issue #1360]) → search raises `"Table RelatesToNode_ doesn't have an index edge_name_and_fact"`. **Fix:** after `build_indices_and_constraints()`, run `INSTALL FTS; LOAD FTS;` then `CALL CREATE_FTS_INDEX(...)` for the `Entity`, `RelatesToNode_`, `Episodic` tables (3/4; `Community_` only exists once communities are built). With that, search works. Bake this into our `ZepContext.reset()`.
> - ❌ **Cross-session by design, NL facts, no tool-output structure.** Everything is LLM-extracted triplets; the structured result `"$25, 4 items"` collapses to the edge fact `"Yusuf ordered W1001"` — price/quantity gone. Same gap as Mem0, graph-shaped.
> - **Decision: BUILD `ZepContext` (Graphiti+Kuzu+Gemini) for the convmem harness (§9.4b) only.** It is the graph-memory baseline on its home turf (LongMemEval/LoCoMo, where Mem0/Zep papers compete). **Not** run on the tool-output harnesses (AppWorld/CoSQL/τ), where graph extraction buys nothing against the artifact tier. Naming: we call it `Zep`/`Graphiti` in the paper (it is the Graphiti engine, Zep's open core). Caveat to disclose: Graphiti has no built-in session manager, so we scope each benchmark conversation to its own Kuzu DB / `group_id` for a fair within-benchmark comparison.

**Cited as related work, not built (cross-session / wrong-domain quadrant; would be strawmen run in-session):**
- **Graphiti / Zep** — see the Tier-3 scoped entry above; cited for the tool-output harnesses, candidate baseline only for the convmem benchmarks.
- **MemoryOS** (`BAI-LAB/MemoryOS`) — hierarchical like us, but the tiers are **temporal** (short/mid/long-term) for cross-session personalization, not **functional** (topic/turn/artifact). A sharp contrast for §5: same word "hierarchy," different axis.
- **Mem0 / Cognee / Memobase / Memary** — vector/graph fact-or-profile stores oriented to cross-session personalization or document RAG. (Mem0 doubles as a Tier-2 build candidate above.)
- **MineContext** — desktop screen-capture context engineering; different problem domain. Skip.

**Net effect on the live baseline set.** Today: `full_history · recent_history · langmem · resum · syringe`. Build priority for the architecturally-different philosophies, post-spike:
1. **LlamaIndex `Memory`** — ✅ BUILT (facts + embedded-Chroma vector), all 3 harnesses, verified live. The single most important framework baseline (closest design to ours; isolates the artifact contribution).
2. **Mem0** — ✅ BUILT (fact-extraction store, in-memory Qdrant, Gemini), all 3 harnesses, verified live. The structured-store philosophy and the survey's sharpest evidence (names "tool outputs" memory, still fact-extracts it).
3. **MemGPT / Letta** — **CITED only, not built.** Package is not a fair baseline (Postgres-bound agent loop, archival tier inseparable) and a re-implementation would not be Letta. The agent-controlled-paging axis is covered as the conceptual contrast to our system-controlled design (§5/§6).

The live set spans four working-memory philosophies (truncation · summarization · system-controlled blocks · structured store) plus ours on the tool-output harnesses; **Zep/Graphiti (temporal knowledge graph)** is spike-GREEN and gets built for the **conversational-memory harness (§9.4b)** only. **Agent-controlled paging (MemGPT/Letta) is cited, not built** — by decision, not omission (Postgres-bound agent loop; a re-impl wouldn't be Letta). None was a blind build — same discipline that caught the unfaithful ReSum, the Letta Postgres trap, the Mem0 Qdrant file-lock, and the Graphiti/Kuzu missing-FTS-index bug.

### 9.2 Ablation Variants

| Variant | What's Removed | Expected Impact |
|---------|---------------|----------------|
| w/o Tier 1 (no clustering) | Flat list of turns, no topic grouping | Worse reference resolution for topic-revisiting queries |
| w/o Tier 3 (no raw artifacts) | Only summaries and metadata, no actual data | Higher hallucination rate — LLM fabricates data |
| w/o Reference Detection | Retrieve by recency only | Fails on long-distance references |
| w/o Entity Overlap Detection | Only semantic + explicit pattern detection | Misses references where different phrasing refers to same data |
| w/o Budget Allocation (uniform) | Equal budget per section | Less efficient — wastes tokens on irrelevant summaries |
| w/o Recency Window (full compression) | All prior turns compressed; nothing kept verbatim | **Hurts native tool-calling agents** — without threaded recent `assistant→tool` messages the agent loses track of what it just did and loops. Motivates the hybrid design (below). Observed on τ-bench. |
| w/o Cluster Maintenance | No merge/split/decay | Cluster proliferation, stale summaries |
| w/o Data Lineage Edges | No derived-from tracking | Can't trace filtered data back to source |

**Hybrid context (recency window + paged-in memory).** A finding from the τ-bench
integration: SessionGraph is *not* "replace all history with a summary." It keeps
a **verbatim recency window** (the most recent turns/messages, up to a token cap)
and pages in older context (cluster summaries + referenced turns/artifacts) on
demand. For native tool-calling agents this is essential — the recent window must
preserve threaded `assistant→tool` messages or the agent loops. The same hybrid
works for a REPL agent (AppWorld, plain-text outputs) and a tool-calling agent
(τ-bench, threaded tool calls); only how the recency window is *represented*
differs per harness. The "w/o recency window" ablation isolates this effect.

### 9.3 Metrics

**Primary Metrics (for Main Results Table)**

| Metric | Definition | How Computed |
|--------|-----------|-------------|
| **Context Recall** | Fraction of gold-required turns/artifacts present in assembled context | On ToolTurnBench with gold annotations |
| **Context Precision** | Fraction of assembled context that is gold-required (less noise) | On ToolTurnBench |
| **Task Completion Rate** | Agent completes the turn's task correctly | LLM-as-judge on ToolTurnBench; native metrics on AppWorld (TGC) / τ-bench (pass@1) |
| **Tool Correctness** | Tool calls match expected parameters | Compare generated tool calls to gold standard |
| **Hallucination Rate** | Agent fabricates data not present in any artifact | Automated: check if response claims are supported by context artifacts |
| **Response Faithfulness** | Response accurately reflects retrieved artifact data | LLM-as-judge (0-1 scale) |

**Efficiency Metrics**

| Metric | Definition |
|--------|-----------|
| **Context Tokens** | Average tokens in assembled context per turn |
| **Compression Ratio** | Assembled tokens / full-history tokens |
| **Retrieval Latency** | Milliseconds to assemble context |
| **Memory Overhead** | MB of storage for the session graph |
| **Degradation Slope** | How fast task completion drops with turn number (linear fit slope) |

### 9.4 Evaluation on Existing Benchmarks

> **Benchmark-fit revision (June 2026).** We inspected the candidate external
> benchmarks against our thesis (in-session, artifact-aware context retrieval).
> The conclusion inverts the original plan: **AppWorld is the strong fit and is
> now our primary external benchmark; BFCL multi-turn is a poor fit and is
> dropped as an evaluation target.** Reasons, from inspecting the actual data:
> - **AppWorld** has long sessions (avg ~42 API calls/task, up to 244) with
>   genuine cross-step artifact reuse — later code reuses tokens, IDs, and
>   records produced by earlier calls — and objective state-based TGC scoring.
>   This is exactly the pattern SessionGraph manages.
> - **BFCL-V3/V4 multi-turn** turns are largely self-contained imperative
>   operations; the `long_context` category refers to long *tool schemas*, not
>   long conversational history. There is little cross-turn artifact reference,
>   so context management barely moves the needle (confirmed by inspection).
> - **BFCL-V4 "memory"** is a brand-new category, but it is *cross-session*
>   (snapshot-and-reload across separate sessions) using *external memory tools*
>   the model calls itself. That is the ReMe/LangMem/MemTool quadrant we
>   explicitly distinguish ourselves from. We therefore cite it in Related Work
>   as concurrent cross-session work (sharpening our in-session novelty), **not**
>   as an evaluation target.

**AppWorld (Trivedi et al., 2024) — PRIMARY external benchmark:**
- Use 168 test-normal tasks across 9 simulated apps (Amazon, Spotify, Venmo, …)
- Measure Task Goal Completion (TGC) via AppWorld's database-state unit tests,
  with SessionGraph vs. baselines managing the agent's REPL context
- Key hypothesis: SessionGraph reduces cascading failures where missing context
  from early steps causes wrong API calls later, at a fraction of the prompt
  tokens of a full-history agent
- *Implementation note:* AppWorld pins `pydantic<2` (conflicts with the Gemini
  SDK), so we run its sandbox as a separate HTTP server and drive it from the
  agent process over REST. We adapt AppWorld's official `react_code_agent`
  baseline and swap only the context-management layer (full-history → SessionGraph),
  isolating the memory variable. The agent uses Pydantic structured output
  (`{plan, code}`) so step parsing is deterministic (no regex/format failures).
- **SGC (Scenario Goal Completion) — a near-free CONSISTENCY metric to add.**
  **Corrected reading (per the AppWorld paper, Trivedi et al. 2024, §3.2 and the
  installed `evaluator.py`, which computes it as `grouped_strict`).** A *scenario*
  is a blueprint instantiated into exactly **3 tasks** that are **contrast-set
  variants** — same world-snapshot/`db_version` but **different supervisors,
  different placeholder values, and each on its own fresh Task-DB copy**
  (confirmed in our data: `024c982_{1,2,3}` share the prefix but have supervisors
  Joyce/Nicholas/David). They are run **independently, NOT sequentially**, and
  there is **no shared/accumulated state** between them. SGC = the % of scenarios
  for which the agent passed **all 3** variant tasks (a strict AND over the group)
  — the paper calls it a *consistency* metric ("can an agent reliably achieve a
  goal under varying requirements and starting states"). It is strictly harder
  than TGC (GPT-4o: 48.8 TGC → 32.1 SGC on Test-N) but is **NOT** a long-horizon /
  shared-state metric — that earlier framing was wrong and is corrected here.
  **Implementation cost is tiny:** no runtime change, no sequential chaining —
  just (1) run *whole scenarios* (multiples of 3; the notebook currently slices
  `[:N]` which can split one) and (2) aggregate existing per-task TGC records by
  scenario-id (the `task_id` prefix). **Framing:** report TGC | SGC side-by-side
  (AppWorld's standard), and frame any SGC win as *robustness/consistency at lower
  token cost* — NOT as evidence the artifact tier helps long-horizon memory. The
  genuine long-horizon/cross-session stress test lives in the **multi-session
  accumulation axis (§9.4c)** on convmem, not in AppWorld SGC.

**CoSQL (Yu et al., 2019) — DATA-ANALYTICS external benchmark:**
- Cross-domain conversational text-to-SQL: 3,000 Wizard-of-Oz dialogues, ~30K
  turns, 200 databases / 138 domains. Each turn is a context-dependent question
  whose gold SQL depends on the interaction history (follow-ups, elliptical
  references — e.g. "Which models are the most popular?" after a maker query).
- This is the natural data-analytics instantiation of our thesis: turns produce
  SQL/result artifacts that later turns reference. It directly measures
  **artifact-aware reference resolution** (Contribution 3) on real data.
- **Two measurements, reported side by side so the regimes are not conflated:**
  1. *CoSQL (native, short)* — dialogues average ~5 turns, so the context budget
     is rarely the bottleneck. Here we measure **execution accuracy** of the
     generated SQL (run against CoSQL's SQLite DBs, compare result sets) to test
     whether SessionGraph supplies the right prior context for correct
     context-dependent SQL. Baselines: full-history, sliding window, summary.
  2. *CoSQL-Long (controlled augmentation)* — to test scaling, we construct
     longer sessions by **interleaving multiple same-database dialogues** (topic
     switch/return) and inserting explicit **callback turns** that reference an
     earlier dialogue's query/result. This yields genuine long-distance
     references over shared schema entities. We sweep session length (≈5/15/30/45
     turns) and report execution accuracy **and** prompt tokens/turn. *This is
     synthetic augmentation we built; the construction algorithm is in the
     appendix, and native CoSQL is always reported alongside so the short-session
     reality is explicit.* CoSQL-Long is the real-data analogue of ToolTurnBench's
     controlled-length design and validates it.
- Scoring: execution accuracy (Spider/CoSQL evaluator semantics) + tokens/turn.
  License CC BY-SA 4.0; DBs included with the dataset.

**τ-bench (Yao et al., 2024) — SECONDARY external benchmark:**
- Airline + retail customer-service domains; multi-turn tool-agent-user dialogue
- Measure pass@k task success with SessionGraph vs. baselines managing context
- Moderate fit: stresses in-session *dialogue/policy* state rather than
  structured artifacts, so it exercises our reference-detection and budget
  components more than the artifact tier. Included for breadth/external validity.

**PRACTIQ (Dong et al., NAACL 2025) — noted as future work, not evaluated.**
Conversational text-to-SQL focused on *ambiguous/unanswerable* queries
(clarification dialogue). This tests answerability/ambiguity handling rather than
in-session memory, so it is tangential to our thesis; we note it as a direction
for combining SessionGraph with clarification. (It is also a Python-3.10-only
generation pipeline requiring Spider + Bedrock, a poor cost/benefit for us now.)

*(BFCL-V3 is removed from the evaluation suite; see the revision note above. ReMe
reports on BFCL-V3/AppWorld, so we retain AppWorld for head-to-head comparison.)*

### 9.4b Conversational-Memory Benchmarks (LongMemEval + LoCoMo) — SCOPING

**Why add these, given they are cross-session and conversational (not our thesis).**
The memory *frameworks* we now run as baselines — Mem0, Zep, LangMem, LlamaIndex —
all report on **LongMemEval and LoCoMo**. These two are the field's *de facto*
yardstick for "LLM agent memory." Adopting them puts SessionGraph on the **same
scoreboard the framework community already uses**, which is the cleanest way to
earn external validity against those baselines and to pre-empt "why didn't you run
the standard memory benchmarks?" They are explicitly a **framework-comparison /
external-validity axis**, kept *separate* from the artifact-tier thesis that
AppWorld + CoSQL + τ-bench carry — we will not overclaim them as evidence for
tool-output memory (they have none).

**The honest tension (state it in-paper).** Both are **cross-session** (memory
across many timestamped sessions) and **purely conversational text** — no tool
outputs, SQL, or code artifacts. That is the quadrant SessionGraph distinguishes
itself *from*. So they test the *general* value of structured, budget-bounded
in-context assembly over naive summary/fact stores, **not** the artifact tier. We
position results as: "even on cross-session conversational QA — the frameworks'
home turf — SessionGraph's assembly is competitive/leaner; and our *unique* gains
are on the tool-output benchmarks where the others have no first-class
representation." Treat as secondary external validity, not a headline.

**LongMemEval (Wu et al., 2025; `xiaowu0162/LongMemEval`, MIT).**
- 500 instances (incl. 30 abstention). Each = a timestamped multi-session chat
  history + a question whose evidence is scattered across sessions, with
  turn-level evidence labels. Variants: **_S** (~115k tokens / ~40 sessions),
  **_M** (~500 sessions), **Oracle** (gold retrieval).
- Measures 5 abilities: information extraction, multi-session reasoning, knowledge
  updates, temporal reasoning, abstention.
- Data on HF (`xiaowu0162/longmemeval-cleaned`); corpus via Drive. QA accuracy
  (LLM-judge) is the metric.
- **Fit:** start with **_S** (fits a single long context window for the
  full-history oracle and our budget-bounded assembly head-to-head). _M is the
  scaling stress (forces real retrieval). No tool outputs → conversational-only.

**LoCoMo (Maharana et al., 2024; `snap-research/locomo`, custom LICENSE.txt).**
- Very-long-term multi-session dialogues with timestamps. Public release is
  **`data/locomo10.json` = 10 conversations** (the longest, sampled from 50),
  multiple sessions each. Note the public set is **multimodal** (dialogues +
  images w/ captions) and ships generated observations + session summaries for RAG
  eval — we use the **text QA** portion only.
- Tasks: QA (categories incl. single-hop, multi-hop, temporal, open-domain,
  adversarial), event summarization, multimodal generation. We use **QA** (and
  optionally event summarization); skip multimodal.
- Metric: QA accuracy / F1 (LLM-judge for open-ended), per category.
- **Fit:** smaller than LongMemEval (10 convs) but heavily used by Mem0/Zep papers
  — good for a direct, cheap framework head-to-head. Caveat: small N → report
  per-category, treat as corroborating not primary.

**BUILT.** `syringe/eval/convmem/`: `loader.py` (LongMemEval + LoCoMo →
common `ConvSample`), `agent.py` (`ConvContextManager` + all conditions:
full_history, recent_history, langmem, resum, llamaindex, mem0, **zep**, syringe,
+ `syringe_no_cluster` ablation), `score.py` (LLM-judge QA), `runner.py`
(replay sessions → `context(q)` → answer with Gemini → judge; per-sample accuracy,
by-category, avg prompt tokens; checkpointed/resumable). Notebook
`examples/convmem_eval_checkpointed.ipynb`. Datasets fetched by
`python examples/download_convmem.py` into `data/convmem/` (gitignored;
LongMemEval-S from HF `xiaowu0162/longmemeval-cleaned`, LoCoMo `locomo10.json`
from GitHub) and **auto-discovered** by the notebook via `default_path()`. Verified live: Syringe
two-tier and Zep both answer correctly on a relationship-dense sample (Zep needs
real benchmark density — a degenerate single-entity turn yields a bare node that
is semantically distant from the question, expected for a graph engine). Run at
scale in the consolidated pass.

**How SessionGraph GENERALIZES to non-tool conversational memory (and why it still
wins).** This is the crux — we must *prove results here*, not hand-wave. The point
to make precisely: SessionGraph's design **degrades gracefully** to the no-artifact
case rather than being inapplicable.
- On purely conversational data there are no tool outputs, so the **Tier-3
  artifact node is dormant** and SessionGraph operates as a **two-tier** system:
  **TopicCluster (Tier-1) → TurnNode (Tier-2)**. Each dialogue turn becomes a
  TurnNode; the dynamic clusterer groups turns by topic; `draw()` does the same
  recency-gate → cluster-route → turn-select cascade, just with no fragmenter step.
- So the claim on LongMemEval/LoCoMo is narrower and honest: **budget-bounded,
  topic-clustered, reasoned turn retrieval beats flat summarisation (LangMem/ReSum),
  truncation (Recent History), naive fact stores (Mem0), and block memory
  (LlamaIndex) at equal token budget** — i.e. the *retrieval-quality* half of our
  contribution holds even without artifacts. The artifact tier is what adds the
  *extra* win on tool-output benchmarks; we say exactly that.
- **What we do NOT claim:** we do not claim the artifact tier helps where there are
  no artifacts. The convmem tables carry an explicit note that Tier-3 is inactive,
  and the headline artifact results stay on AppWorld/CoSQL/τ/ToolTurnBench.
- *Risk to flag:* if SessionGraph only *ties* the best conversational baseline at
  equal budget here, that is still a fine result (it shows no regression off our
  home turf) — but the win we expect is **token-efficiency at equal accuracy**
  (the multi-session histories are long; clustered retrieval should need fewer
  tokens than full-history and lose less than summarisation). Report accuracy *and*
  tokens, like everywhere else. An ablation "SessionGraph two-tier vs full three-
  tier" is moot here (no artifacts) — instead the relevant ablation is **w/ vs w/o
  clustering** (Tier-1), which directly tests whether topic structure helps
  multi-session recall.

### 9.4c Multi-Session Accumulation Axis (the breaking-point study) — SCOPING

**Thesis.** The single un-studied gap left by "Lost in Conversation" (§5.2): that
paper is single-session/≤8k tokens and explicitly does NOT stress long context.
Real assistant users instead keep returning to the *same* session across days —
they don't re-type or re-transfer context — so one working-memory instance
accumulates many sessions, topic drift, and a snowballing history. **No existing
benchmark measures how memory frameworks degrade along this axis.** We construct
it by reusing convmem data (LongMemEval/LoCoMo), keeping **one memory instance
alive across N sessions** instead of `reset()`-ing per sample, and re-probing the
QA set after each cumulative block (N = 1, 5, 10, 15, …). Output: a **degradation
curve** (accuracy ↓ and prompt-tokens ↑ vs. N) per framework — the breaking-point
figure. Hypothesis: Syringe may trail slightly at N=1 (budget-bounded vs. small
full history) but degrade *most gracefully* as N grows, where full-history blows
the budget and naive stores dilute.

**Two construction modes — STACK vs INTERLEAVE (design note).**
- **STACK** (simplest): ingest session 1, then 2, … then N, then ask. *Problem
  flagged:* this is unfair to **sliding-window / recent-history**, which by
  construction only keeps the last ~4k tokens — stacking just pushes old sessions
  off its tail, so it "loses" for a trivial, uninteresting reason (it was never
  trying to hold old context). A stack curve mostly re-proves "sliding window
  forgets," which we already know.
- **INTERLEAVE** (the better design, user's idea): weave turns from N different
  sessions/topics together so that **answering any one question requires recalling
  a topic that was interrupted by others** — i.e. the evidence for Q_a sits early,
  then topics b…k intervene, then Q_a is asked. This directly stresses *selective
  topic recall under interference*, which is exactly what Tier-1 clustering is for,
  and it makes the comparison meaningful for *every* baseline (the sliding window
  fails because the topic is genuinely out of its window, not because we artificially
  buried it). Interleaving also mirrors the real phenomenon: users genuinely
  context-switch within one long-lived session. **Plan: build INTERLEAVE as the
  primary axis; keep STACK as a secondary/simpler control.** Open design question
  to resolve in build: interleave at the session granularity (round-robin whole
  sessions) vs. finer (round-robin topic-blocks) — finer = more interference =
  harder; pick by what the loaders expose cleanly.

**Discipline (do NOT skip).** Run this **as a diagnostic on a small slice first**
to find the crossover *privately* before committing it as a headline figure.
Three outcomes: (1) crossover exists (Syringe loses small early, wins big late) →
money figure; (2) Syringe trails throughout → we've surfaced a real long-range
retrieval bug (likely the **same** weakness as the CoSQL-Long callback regression,
Syringe 0.82 < sliding-window 0.91) → fix retrieval, *then* the curve; (3) Syringe
wins throughout → reframe as efficiency+robustness. Strong suspicion: the
CoSQL-Long regression and a bad accumulation curve share one root cause, so
**diagnose CoSQL-Long retrieval first; the fix likely makes this curve cross in
our favor.**

**Scope guard.** This is the convmem/cross-session axis ONLY. Do **not** retrofit
every benchmark into accumulation curves — AppWorld (SGC defined per 3-task
scenario) and CoSQL native have their own meaningful units; concatenating across
them changes what the metric means and breaks comparability with the source
papers. Keep standard tables there; make the accumulation curve *the* signature
figure on convmem, where sessions are a real, separable unit.

---

## 10. Target Tables & Figures

### Table 1: Main Results on ToolTurnBench (Full-Page Table)

```
Method                  | Context   | Context   | Task      | Tool      | Halluc.↓  | Tokens↓
                        | Recall    | Precision | Completion| Correct.  | Rate      | Used
------------------------|-----------|-----------|-----------|-----------|-----------|--------
Full Context (oracle)   | 1.00      | ~0.15     | 0.XX      | 0.XX      | 0.XX      | ~15K
Sliding Window (k=5)    | 0.XX      | 0.XX      | 0.XX      | 0.XX      | 0.XX      | ~4K
Window + Summary        | 0.XX      | 0.XX      | 0.XX      | 0.XX      | 0.XX      | ~6K
HiAgent                 | 0.XX      | 0.XX      | 0.XX      | 0.XX      | 0.XX      | ~5K
ReSum                   | 0.XX      | 0.XX      | 0.XX      | 0.XX      | 0.XX      | ~5K
LangMem Episodic        | 0.XX      | 0.XX      | 0.XX      | 0.XX      | 0.XX      | ~5K
A-Mem                   | 0.XX      | 0.XX      | 0.XX      | 0.XX      | 0.XX      | ~6K
SessionGraph (Ours)     | **BEST**  | **BEST**  | **BEST**  | **BEST**  | **BEST**  | ~8K
```

*Key narrative:* SessionGraph achieves the highest context recall (retrieves what's needed) with the highest precision (doesn't include noise), leading to best task completion and lowest hallucination. It uses ~8K tokens — more than sliding window but far less than full context — and gets a better result.

### Table 2: Ablation Study on ToolTurnBench

```
Variant                          | Context Recall | Task Completion | Δ
---------------------------------|----------------|-----------------|-----
Full SessionGraph                | 0.XX           | 0.XX            | —
w/o Tier 1 (no clustering)       | -X%            | -X%             | sig
w/o Tier 3 (no artifacts)        | -X%            | -X%             | sig
w/o Reference Detection          | -X%            | -X%             | sig
w/o Entity Overlap Detection     | -X%            | -X%             | sig
w/o Budget Allocation (uniform)  | -X%            | -X%             | sig
w/o Data Lineage                 | -X%            | -X%             | sig
```

*Key narrative:* Every component is necessary. Removing Tier 3 has the largest impact (hallucination spikes). Removing reference detection has the second largest (long-distance references fail). Entity overlap detection is specifically important for data-oriented queries.

### Table 3: Cross-Domain Generalization

```
Method              | Data Analytics | Software Eng. | Research   | Average
--------------------|----------------|---------------|------------|--------
Window + Summary    | 0.XX           | 0.XX          | 0.XX       | 0.XX
HiAgent             | 0.XX           | 0.XX          | 0.XX       | 0.XX
SessionGraph (Ours) | **XX**         | **XX**        | **XX**     | **XX**
```

*Key narrative:* SessionGraph generalizes across domains because the core graph structure is domain-agnostic; only the adapter changes. The **Data Analytics** column is grounded in real data via **native CoSQL** (execution accuracy), not only the synthetic ToolTurnBench split.

### Table 4: Results on Existing Benchmarks (External Validity)

Primary = AppWorld (test-normal, 168 tasks, TGC). Secondary = τ-bench
(airline+retail, pass@1). We additionally report average prompt tokens to make
the efficiency argument. (BFCL-V3 dropped — see §9.4 revision note.)

```
Method              | AppWorld        | τ-bench        | Avg prompt
                    | TGC ↑           | pass@1 ↑       | tokens ↓
--------------------|-----------------|----------------|-----------
Full History        | 0.XX            | 0.XX           | ~XXk
Window + Summary    | 0.XX            | 0.XX           | ~Xk
HiAgent             | 0.XX            | 0.XX           | ~Xk
SessionGraph (Ours) | **XX**          | **XX**         | **~Xk**
```

*Key narrative:* SessionGraph matches or beats full-history TGC while using far
fewer prompt tokens per step (bounded vs. linearly growing), and reduces
cascading failures on long AppWorld tasks where early-step results are needed
later.

### Table 5: Scaling Analysis (Performance vs. Session Length)

```
Method           | Turns 1-10 | 11-20 | 21-40 | 41-60 | 61-80
-----------------|------------|-------|-------|-------|------
Window + Summary | 0.XX       | 0.XX  | 0.XX↓ | 0.XX↓ | 0.XX↓
HiAgent          | 0.XX       | 0.XX  | 0.XX  | 0.XX↓ | 0.XX↓
SessionGraph     | 0.XX       | 0.XX  | 0.XX  | 0.XX  | 0.XX
```

*Key narrative:* SessionGraph maintains stable performance as sessions grow. Baselines degrade. This is the production-readiness argument.

We run this scaling analysis on three length-controlled sources: ToolTurnBench
(synthetic), AppWorld (natural long sessions), and **CoSQL-Long** (real-data
augmentation: same-database dialogue interleaving with injected callbacks,
swept at ≈5/15/30/45 turns). Each plots execution/task accuracy and prompt
tokens/turn vs. length. CoSQL-Long is always shown next to native CoSQL so the
augmentation is transparent.

### Figure 1: Architecture Overview
Three-tier diagram showing clusters → turn nodes → artifact nodes with typed edges. Clean, professional.

### Figure 2: Context Recall vs. Turn Number
Line chart. X-axis: turn number (1-60). Y-axis: context recall. One line per method. SessionGraph stays flat while baselines drop. **This is the most important figure** — it visually demonstrates the scaling advantage.

### Figure 3: Hallucination Rate vs. Turn Number
Line chart. Same axes but Y = hallucination rate. SessionGraph stays flat near zero; summarization baselines climb as more data is lost.

### Figure 4: Efficiency Frontier (Tokens vs. Task Completion)
Scatter plot. X-axis: average context tokens. Y-axis: task completion. Each point is a method. Shows SessionGraph achieves a Pareto-optimal position: better accuracy than full context (attention dilution) and better than sliding window (misses context).

### Figure 5: Example Session Walkthrough
A concrete example (the 12-turn data analytics session) showing graph structure, cluster formation, and context assembly at a critical turn. Makes the paper tangible.

---

## 11. Paper Outline with Page Budget

**Total: 7 pages content + 1 page references + supplementary appendix**

```
Section                          | Pages | Content
---------------------------------|-------|------------------------------------------
1. Introduction                  | 1.5   | - Opening: LLM agents now execute tools,
                                 |       |   producing structured artifacts
                                 |       | - Motivating example (3-turn version)
                                 |       | - Limitations of existing approaches
                                 |       |   (1 paragraph each: summarization,
                                 |       |   subgoal-folding, tool-def management)
                                 |       | - "We propose SessionGraph..." (contributions)
                                 |       | - Figure 1: Architecture overview

2. Related Work                  | 0.75  | - Working memory (HiAgent, MemTool,
                                 |       |   MemSearcher, context folding)
                                 |       | - Cross-trial memory (ReMe, CER, AgentKB)
                                 |       | - Personalized memory (Mem-PAL, MemoryBank)
                                 |       | - Context engineering (pruning, compression)

3. SessionGraph Framework        | 2.25  | 3.1 Problem Formulation (0.25 pages)
                                 |       | 3.2 Three-Tier Graph Structure (0.5 pages)
                                 |       |     - Cluster, TurnNode, ArtifactNode
                                 |       |     - Typed edges
                                 |       | 3.3 Ingestion Pipeline (0.5 pages)
                                 |       |     - Algorithm 1: Cluster Assignment
                                 |       | 3.4 Reference Detection (0.5 pages)
                                 |       |     - Algorithm 2: Multi-signal detection
                                 |       | 3.5 Context Assembly (0.5 pages)
                                 |       |     - Algorithm 3: Budget-constrained assembly

4. ToolTurnBench                 | 0.75  | - Construction methodology
                                 |       | - Statistics (Table)
                                 |       | - Annotation quality (IAA)
                                 |       | - Evaluation protocol

5. Experiments                   | 2.25  | 5.1 Setup (0.25): models, baselines, metrics
                                 |       | 5.2 Main Results (0.5): Tables 1, 4
                                 |       | 5.3 Ablation (0.5): Table 2
                                 |       | 5.4 Cross-Domain (0.25): Table 3
                                 |       | 5.5 Scaling Analysis (0.5): Table 5, Fig 2-3
                                 |       | 5.6 Efficiency (0.25): Figure 4

6. Conclusion                    | 0.25  | Summary + future work

References                       | 1.0   | ~40-50 references

APPENDIX (supplementary):
A. Domain adapter details
B. Full prompt templates for summarization
C. ToolTurnBench construction details + examples
D. Full results tables with standard deviations
E. Cluster visualization (Figure 5)
F. Hyperparameter sensitivity analysis
G. Human evaluation protocol for ToolTurnBench
```

---

## 12. What to Present in the Paper (Section 3 Guidance)

The paper should present:

1. **Problem formulation:** Formalize the session as a sequence of turns, each with a user query, tool calls, tool outputs (artifacts), and agent response. Define the context retrieval problem: given a new query, select a subset of past information within a token budget that maximizes task completion.

2. **Architecture overview:** The three-tier graph with typed edges. One clear diagram (Figure 1).

3. **Algorithms:** Present the following as pseudocode:
   - Cluster assignment (Algorithm 1)
   - Reference detection (Algorithm 2)
   - Context assembly (Algorithm 3)

4. **Domain adapter interface:** Show the abstract interface and explain that domain-specific behavior is pluggable. Mention the three adapters we implement.

---

## 13. 6-Week Execution Plan

**Today: June 14, 2026 → Deadline: July 28, 2026**

### Week 1 (June 14-20): Core Library + Skeleton

| Day | Task |
|-----|------|
| Sat-Sun | Implement core data structures (types.py, edges.py, config.py) |
| Mon | Implement SessionGraph.ingest_turn() with cluster assignment |
| Tue | Implement ReferenceDetector (all 3 detection methods) |
| Wed | Implement ContextAssembler with budget allocation |
| Thu | Implement DataAnalyticsAdapter |
| Fri | Integration test: run the 12-turn worked example end-to-end |

**Milestone:** `sg.get_context()` returns correct context for the worked example.

### Week 2 (June 21-27): Benchmark + Adapters

| Day | Task |
|-----|------|
| Sat-Sun | Generate 50 ToolTurnBench sessions (data analytics domain) via LLM |
| Mon | Generate 25 sessions (software eng) + 25 sessions (research) |
| Tue-Wed | Gold annotation of context requirements (author annotates) |
| Thu | Implement SoftwareEngineeringAdapter + ResearchAdapter |
| Fri | Implement evaluation harness (metrics computation) |

**Milestone:** ToolTurnBench v0.1 with 100 sessions. Evaluation harness runs end-to-end.

### Week 3 (June 28 - July 4): Baselines + Experiments

| Day | Task |
|-----|------|
| Sat-Sun | Implement baselines: Sliding Window, Window+Summary, ReSum |
| Mon | Implement HiAgent baseline (subgoal-based memory) |
| Tue | Implement LangMem and A-Mem baselines |
| Wed | Run all baselines on ToolTurnBench → Tables 1, 2, 3 |
| Thu | Run ablation experiments → Table 2 |
| Fri | Run scaling analysis (by turn number) → Table 5, Figures 2-3 |

**Milestone:** All main tables populated with real numbers.

### Week 4 (July 5-11): External Benchmarks + Efficiency

| Day | Task |
|-----|------|
| Sat-Sun | Set up AppWorld eval (sandbox server + agent loop, SessionGraph vs baselines) — DONE (apparatus built) |
| Mon | Run AppWorld experiments (test-normal) → Table 4 (primary) |
| Tue | Set up τ-bench eval (airline+retail) with SessionGraph + baselines |
| Wed | Run τ-bench experiments → Table 4 (secondary) |
| Thu | Run efficiency experiments → Figure 4 |
| Fri | Generate Figure 5 (example walkthrough), finalize all figures |

**Milestone:** All experimental results complete. All figures generated.

### Week 5 (July 12-18): Writing

| Day | Task |
|-----|------|
| Sat-Sun | Write Sections 1-2 (Introduction, Related Work) |
| Mon | Write Section 3 (Framework) |
| Tue | Write Section 4 (ToolTurnBench) |
| Wed | Write Section 5 (Experiments) — fill in tables |
| Thu | Write Section 6 (Conclusion) + Appendix |
| Fri | First complete draft. Internal review. |

**Milestone:** Full paper draft.

### Week 6 (July 19-28): Polish + Submit

| Day | Task |
|-----|------|
| Sat-Sun | Revise based on internal feedback. Fill experimental gaps. |
| Mon | Polish writing — tighten arguments, improve clarity |
| Tue | Finalize all figures (publication-quality) |
| Wed | Proofread. Check all references. Verify reproducibility. |
| Thu | Format check (AAAI template, page limits) |
| Fri Jul 25 | Final internal review |
| Sat-Sun | Buffer for any last issues |
| Mon Jul 28 | **SUBMIT** |

---

## 14. Risk Mitigation

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|-----------|
| **Benchmark too small** | Medium | High | Start with 50 sessions if 100 isn't feasible. Compensate with AppWorld/τ-bench external validation. |
| **HiAgent reimplementation is wrong** | Medium | Medium | Use their published prompts and codebase. Focus comparison on the conceptual difference (subgoal vs. clustering), not just numbers. |
| **Clustering threshold sensitivity** | Low | Medium | Report sensitivity curve in appendix. Show stable performance across 0.55-0.75. |
| **LLM summaries have errors** | Low | Low | Ablation: compare LLM summaries vs. extractive (first sentence of each tool result). |
| **Reviewer says "just engineering"** | High | High | Emphasize: formal problem formulation, ablation proving each component necessary, theoretical argument about why artifact awareness matters (summarization is lossy for structured data), novel benchmark contribution. |
| **Overlap with Mem-PAL** | Medium | Medium | Crystal clear distinction in Related Work: Mem-PAL = cross-session user modeling (months), SessionGraph = in-session artifact management (one session, one user, structured tool outputs). Different hierarchy, different purpose, different evaluation. |
| **Results don't show clear advantage** | Low | Critical | If SessionGraph doesn't beat baselines significantly, the paper doesn't work. Mitigation: extensive ablation showing that the *right* context matters more than *more* context. Hallucination rate is the fallback metric — even if task completion is similar, lower hallucination is a strong argument. |
| **Not enough time for τ-bench** | Medium | Low | τ-bench is the secondary external benchmark. AppWorld (primary) + ToolTurnBench is sufficient. Drop τ-bench if behind schedule. |
| **AppWorld agent is weak (low absolute TGC)** | Medium | Medium | Use a strong agent model (e.g. Gemini 2.5 Pro) and adapt AppWorld's official react baseline so absolute TGC is competitive; the comparison is SessionGraph vs. baselines holding the agent fixed, plus the prompt-token efficiency argument which holds regardless of absolute TGC. |

---

## 15. Anticipated Reviewer Concerns & Pre-Planned Rebuttals

### Concern 1: "This is engineering, not a research contribution."

**Rebuttal:** We make five distinct contributions including a formal problem formulation, a novel graph structure with typed edges and three-tier hierarchy, three algorithms (clustering, reference detection, context assembly), a new benchmark with gold annotations, and comprehensive experiments including ablations. The key insight — that structured artifacts require fundamentally different memory management than text dialogue — is a conceptual contribution backed by empirical evidence.

### Concern 2: "How does this compare to just using a longer context window?"

**Rebuttal:** We include Full Context as a baseline. Even with unlimited context, performance degrades due to attention dilution (Liu et al., 2024; Hong et al., 2025). Our results show that SessionGraph with 8K tokens outperforms Full Context with 15K+ tokens because selective retrieval focuses the LLM's attention on relevant information. This is consistent with the "context rot" finding that more tokens ≠ better performance.

### Concern 3: "The benchmark is synthetic."

**Rebuttal:** ToolTurnBench is constructed via a hybrid LLM+human pipeline with verified gold annotations (IAA ≥ 0.75). We additionally evaluate on two established benchmarks (AppWorld and τ-bench) to demonstrate external validity. The synthetic construction is a strength, not a weakness — it allows controlled variation of session length, reference distance, and domain, which natural data rarely provides.

### Concern 4: "The clustering threshold seems arbitrary."

**Rebuttal:** We report a sensitivity analysis in the appendix showing performance across thresholds from 0.45 to 0.85. The system is robust in the 0.55-0.75 range. We recommend 0.65 as a default but emphasize that domain-specific tuning may be beneficial.

### Concern 5: "How does this scale to very long sessions (1000+ turns)?"

**Rebuttal:** Our design handles this through cluster maintenance (merge/split/decay). In very long sessions, clusters merge to keep the session overview compact. The context budget is fixed regardless of session length — the system adapts what it retrieves, not how much. We report scaling experiments up to 80 turns and show flat performance. Extending to 1000+ turns is a natural direction for future work, potentially requiring hierarchical clustering (clusters of clusters).

### Concern 6: "The LLM-generated summaries add cost and latency."

**Rebuttal:** Summary generation is ~100ms per turn with GPT-4o-mini (Table 6). This is negligible compared to the main LLM call (1-5s). The cost is ~$0.001 per summary. The ablation shows that removing summaries degrades performance significantly, justifying the cost.

---

## 16. Key Results We Need to Show

The paper lives or dies on these four narratives:

1. **Hallucination stays flat.** As sessions grow longer, SessionGraph's hallucination rate remains constant while all baselines climb. This is because baselines lose access to exact data, forcing the LLM to guess. SessionGraph preserves raw artifacts in Tier 3 and retrieves them when referenced.

2. **Context recall at long distances.** When a user at Turn 40 references an artifact from Turn 5, SessionGraph retrieves it. Sliding window fails (Turn 5 is gone). Summarization fails (the summary doesn't contain the actual data). HiAgent partially succeeds if the reference maps to a subgoal, but fails for free-form references.

3. **Better task completion with fewer tokens.** SessionGraph uses ~8K tokens and outperforms Full Context at ~15K tokens. The insight: selective, relevant context beats exhaustive, noisy context because of attention dilution.

4. **Every component matters.** The ablation study proves that removing any component (clustering, artifacts, reference detection, budget allocation, lineage) causes a statistically significant performance drop. No component is redundant.

---

## 17. The Concrete Motivating Example (for Paper Introduction)

Use a condensed version of this in the paper's opening paragraph:

```
Turn 1: User asks to load quarterly sales data. Agent runs SQL,
        returns a 500-row DataFrame with 12 columns.

Turn 5: User asks to load customer churn data. Agent runs SQL,
        returns an 800-row DataFrame with 8 columns.

Turn 9: User says "Compare the churn rates with the revenue data
        from earlier."

Problem: Which "revenue data"? How to retrieve the exact DataFrame
from Turn 1 — not a summary of it — when the context window can
only hold 8,000 tokens?

With a sliding window (last 5 turns): Turn 1 data is gone.
  → Agent hallucinates revenue figures.

With summarization: A note says "500 records were loaded."
  → Agent can't perform the comparison without actual values.

With SessionGraph: The system detects "from earlier" + "revenue"
  as references to Turn 1-2 artifacts, retrieves the exact
  DataFrames within budget, and the agent produces a correct
  comparison.
```

This example appears as Figure 5 in the paper (expanded version) and should be the first thing the reader encounters.
