# Syringe: AAAI 2027 Paper Strategy

## Submission Details

- **Conference:** AAAI 2027 (Main Technical Track)
- **Deadline:** July 28, 2026
- **Format:** 7+1 pages (7 content + 1 references) + supplementary appendix
- **Title (working):** *Syringe: Hierarchical Graph-Structured Memory for Tool-Augmented Multi-Turn Agent Sessions*

---

## What Syringe Is

Syringe is a Python library providing **hierarchical graph-structured session memory** for LLM agents that use tools across long multi-turn conversations. Three-tier graph:

- **Tier 1 (TopicCluster):** Dynamic semantic clusters with rolling summaries and centroid embeddings — the session "table of contents."
- **Tier 2 (TurnNode):** Records user query, tool calls, summaries, entity metadata, reference links to other turns.
- **Tier 3 (ArtifactNode):** Raw tool outputs (DataFrames, SQL results, code) with schemas, compact representations, and data lineage edges.

On purely conversational data (no tools), the Tier-3 artifact node is dormant and Syringe operates as a two-tier system — this is how it runs on LoCoMo/LongMemEval.

---

## Problem & Thesis

**Problem:** In sessions of 20–100+ turns, existing systems either summarize everything (losing exact data), keep everything (exceeding context limits), or manage tool *definitions* (MemTool) but never tool *outputs*.

**Thesis:** A three-tier hierarchical graph that separately manages topical summaries, tool-execution metadata, and raw structured artifacts enables significantly better context retrieval and task completion compared to flat summarization, subgoal-based folding, or tool-definition management.

**Positioning statement:**
> While HiAgent pioneered hierarchical working memory through subgoal-based chunking, it treats all context as text. MemTool manages tool definitions, not outputs. ReMe and AgentKB advance procedural memory for cross-trial learning but not within-session state. Mem-PAL does heterogeneous memory but for cross-session personalization. Syringe is the first system that unifies topical clustering, tool-execution tracking, and raw artifact storage for budget-constrained context retrieval within tool-augmented sessions.

---

## Contributions

1. **Three-tier hierarchical graph memory** — TopicCluster / TurnNode / ArtifactNode with typed edges. Schema-driven: artifact tier activates automatically when `tool` messages are present; dormant otherwise (no domain hard-coding).
2. **Dynamic topical clustering** — online semantic clustering with floor/ceiling guardrails, merge/split maintenance, and re-clustering via P1 (deterministic 2-means) + P2 (one LLM call over summaries).
3. **Artifact-aware reference resolution** — multi-signal: explicit patterns + embedding similarity + entity-overlap. Reference edges are first-class (TurnNode.references), used for cross-cluster link traversal at retrieval.
4. **Budget-constrained context assembly** — cascaded retrieval: cluster router → turn selector (hybrid 65% semantic + 35% BM25) → adjacency expansion → link traversal → relevance ranking → completeness check → CoN reading layer.
5. **ToolTurnBench benchmark** — multi-turn tool-augmented sessions with per-turn gold context annotations (100 sessions, 3 domains). *Status: pending construction.*

---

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
| **Proactive Memory Agent** (Wu et al., Meta AI, arXiv:2607.08716, Jul 2026) | Memory as *intervention policy*: a second agent maintains a structured bank (status/knowledge/procedural) and decides WHEN to inject a reminder vs stay silent; +8.3pp Terminal-Bench 2.0, +6.8pp τ²-Bench | Orthogonal axis: they decide *when* text-reminders enter the loop; we decide *what* enters under a token budget, with first-class structured tool outputs (their bank is text-only — the artifact gap remains). Cite for: (a) "behavioral state decay" naming — info present in context stops influencing decisions — which motivates our selective-dose-vs-full-context claim; (b) their ablation showing passive full-bank exposure < selective injection (mirrors our budget-trim vs dump-everything); (c) their Mem0 baseline protocol (vector+BM25 top-10). Note they evaluate on τ²-Bench (dual-control successor to τ-bench) — flag our τ-bench version explicitly. |

**Key finding from baseline survey:** No surveyed framework has a first-class representation for structured tool outputs (SQL result sets, DataFrames, code output). All treat memory as text/facts/entities. This is the gap Syringe fills — and Mem0's docs even *name* "working memory (tool outputs)" while still fact-extracting it to lossy prose.

---

## Evaluation Strategy

### Live Baselines (all harnesses)

| Philosophy | Baseline | Status |
|---|---|---|
| Truncation | Recent History | ✅ built |
| Summarization | LangMem, ReSum | ✅ built |
| System-controlled block memory | LlamaIndex Memory (facts + embedded-Chroma) | ✅ built |
| Structured store + retrieve | Mem0 (in-memory Qdrant, Gemini) | ✅ built |
| Temporal knowledge graph | Zep/Graphiti (convmem only) | ✅ spike GREEN |
| Full context (oracle) | full_history | ✅ built |
| Hierarchical assembly | Syringe | ✅ |

A-Mem and MemGPT/Letta: cited only (A-Mem because it requires OpenAI/Ollama; Letta because Postgres-bound).

### Benchmarks

**Primary:** AppWorld (168 test-normal tasks, TGC metric). Long sessions with genuine cross-step artifact reuse. Holds agent fixed, varies context management. SGC (scenario goal completion) reported alongside TGC as robustness metric.

**Secondary:** τ-bench (airline+retail, pass@1). Exercises dialogue/policy state more than artifact tier — included for breadth.

**Data-analytics:** CoSQL (native, short) — execution accuracy on real conversational text-to-SQL. CoSQL-Long (synthetic augmentation: interleaved same-DB dialogues + callback turns) — scaling analysis up to ~45 turns.

**Conversational (framework comparison axis):** LongMemEval (_S variant; 500 instances) + LoCoMo (locomo10, 10 conversations). These are cross-session, conversational — not the artifact thesis but the field's de facto framework yardstick. Report them separately; claim: "budget-bounded, topic-clustered retrieval beats flat summarization/fact-stores even on conversational home turf."

**Multi-session accumulation axis:** Keep one memory instance alive across N sessions (N=1,3,6,…); probe QA after each. INTERLEAVE mode (topics weaved together) is the primary design — directly stresses selective recall under topic interference. Degradation curve = the signature figure.

**ToolTurnBench (ours):** 100 sessions × 3 domains, per-turn gold context annotations. Pending construction. Primary contribution benchmark.

### Two-Axis Measurement (current eval harness)

- **Axis 1:** LLM-judge (0/1) + F1 (partial match) — task/QA accuracy
- **Axis 2:** recall@k — retrieval quality (which gold-evidence turns appeared in context)

### Ablation Variants

| Variant | Expected impact |
|---|---|
| w/o Tier 1 (no clustering) | Worse reference resolution for topic-revisiting queries |
| w/o Tier 3 (no artifacts) | Higher hallucination — LLM fabricates data |
| w/o reference detection | Fails long-distance references |
| w/o entity overlap | Misses references using different phrasing |
| w/o budget allocation (uniform) | Less efficient; wastes tokens on irrelevant summaries |
| w/o recency window | Hurts tool-calling agents (loops without recent tool messages) |
| w/o cluster maintenance | Cluster proliferation, stale summaries |
| w/o CoN reading | Buried gold turns; context overload |

### Key Metrics

- Context recall / precision (ToolTurnBench gold annotations)
- Task completion rate (AppWorld TGC, τ-bench pass@1, CoSQL exec accuracy)
- F1 + LLM-judge (convmem QA)
- recall@k (retrieval quality)
- Avg prompt tokens (efficiency argument)
- Hallucination rate (ablation)

---

## Paper Outline

```
§1 Introduction (1.5p)  — motivating example, 3-turn version; limitations of existing; contributions
§2 Related Work (0.75p) — working memory, cross-trial memory, personalized memory, context engineering
§3 Syringe Framework (2.25p)
   3.1 Problem formulation
   3.2 Three-tier graph structure (TopicCluster / TurnNode / ArtifactNode + edges)
   3.3 Ingestion pipeline (Algorithm 1: cluster assignment)
   3.4 Reference detection (Algorithm 2: multi-signal)
   3.5 Context assembly (Algorithm 3: budget-constrained cascade)
§4 ToolTurnBench (0.75p) — construction, stats, IAA
§5 Experiments (2.25p)
   5.1 Setup
   5.2 Main results (Tables 1, 4)
   5.3 Ablation (Table 2)
   5.4 Cross-domain (Table 3)
   5.5 Scaling / multi-session accumulation (Table 5, Figures 2–3)
   5.6 Efficiency (Figure 4)
§6 Conclusion (0.25p)
References (1p)
Appendix: adapter details, prompt templates, ToolTurnBench construction, full tables, cluster visualization, hyperparameter sensitivity
```

---

## Key Narratives (the paper lives or dies on these)

1. **Hallucination stays flat.** As sessions grow, Syringe's hallucination rate is constant; baselines climb because they lose exact data.
2. **Context recall at long distances.** Turn 40 reference to Turn 5 artifact: sliding window fails (gone), summarization fails (data lost), Syringe retrieves it.
3. **Better task completion with fewer tokens.** Syringe at ~8K tokens outperforms full-context at ~15K+ due to selective attention (avoids context rot).
4. **Every component necessary.** Ablation proves each tier and each mechanism contributes; no redundancy.

---

## Anticipated Reviewer Concerns

**"Just engineering?"** → Formal problem formulation, three algorithms, novel benchmark, ablation proving each component necessary. Core insight (structured artifacts ≠ text dialogue) is a conceptual contribution backed empirically.

**"Just use a longer context window?"** → Full Context is a baseline. Even with unlimited context, performance degrades (Lost in the Middle, Context Rot). We show Syringe at 8K outperforms Full Context at 15K.

**"Benchmark is synthetic?"** → Hybrid LLM+human pipeline, IAA ≥ 0.75, plus AppWorld and τ-bench for external validity. Synthetic is a strength: controlled variation of session length, reference distance, domain.

**"How does it scale to 1000+ turns?"** → Cluster maintenance (merge/split/decay) keeps overhead bounded. Fixed context budget regardless of session length. 1000+ turns = future work with hierarchical clustering.

**"Overlap with A-Mem?"** → We borrow link-traversal; our contribution: schema-driven tiers + artifact activation for tool agents (A-Mem is conversation-only), hybrid+threshold retrieval, domain-general across tool + conversational benchmarks.

---

## 6-Week Timeline (from June 14, 2026)

| Week | Focus | Milestone |
|---|---|---|
| 1 (Jun 14-20) | Core library + skeleton | `draw()` returns correct context on worked example |
| 2 (Jun 21-27) | ToolTurnBench construction + adapters | 100 sessions annotated |
| 3 (Jun 28-Jul 4) | Baselines + main experiments | Tables 1–3 with real numbers |
| 4 (Jul 5-11) | AppWorld + τ-bench + figures | All results complete |
| 5 (Jul 12-18) | Writing | Full draft |
| 6 (Jul 19-28) | Polish + submit | **SUBMIT Jul 28** |

*Status as of 2026-06-26: Core library built and running. All framework baselines (LangMem, ReSum, Mem0, LlamaIndex, Zep) built and verified. AppWorld apparatus built. CoSQL, τ-bench, convmem harnesses all live. Multi-session accumulation benchmark running. ToolTurnBench construction and writing remain.*
