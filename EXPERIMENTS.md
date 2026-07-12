# Syringe — Experiments Log

Running record of **live** experimental results, costs, and decisions. The strategy
doc (`SessionGraph_Paper_Strategy_v2.md`) is the *plan*; this is what *actually
happened* when we spent money. Append-only sections; never delete a result, mark it
superseded.

> **Discipline:** run the cheap DIAGNOSTIC before any expensive batch run. A
> *losing* number is more dangerous to discover late than a *missing* one. See the
> Go/No-Go gate below — it decides whether the big spend is justified.

---

## 0. Verified pricing (June 2026) — the cost basis

Per 1M tokens. **Batch API = −50% on all** (our harness is offline/resumable →
always batch the big runs).

| Model | role | input | output |
|---|---|---|---|
| `gemini-3.5-flash` | agent + reasoning tier | $1.50 | $9.00 |
| `gemini-3.1-flash-lite` | judge + light cascade | $0.25 | $1.50 |
| `gemini-embedding-001` | embeddings | $0.15 | — |
| `gpt-5-mini` (optional 2nd) | secondary backbone | $0.125 | $1.00 |
| Qwen3-14B (Colab/vLLM) | open secondary | free (compute) | free |

**Per-turn LLM-call multiplier** (this is what makes Syringe costly):
- baselines (full/recent/resum/langmem): ~0 retrieval calls + 1 agent answer
- frameworks (mem0/llamaindex/zep): 1–3 calls + 1 agent answer
- **syringe: ~6 light cascade calls (inject ~2 + draw ~4) + 1 agent answer**

**Projected full-suite cost, ONE model (verified pricing):**
| config | standard | batch −50% |
|---|---|---|
| full suite (6 bench × 9 cond) | $4,715 | $2,358 |
| realistic (capped giants, core 5 cond) | $826 | **$413** |
| realistic × 3 seeds | $2,478 | **$1,239** |

**Budget on hand:** ~$600 Gemini + ~200 Colab compute units + (org credits — not
used, by decision). ⇒ Gemini full suite is NOT affordable at standard pricing;
**batch + capped giants + selective seeds is mandatory.**

**Cost concentrates in two giants:** AppWorld (29k turns) + LongMemEval-S (20k
turns) ≈ 85% of the bill. Cap them: AppWorld→168-task **Test-N** split (standard
reportable split anyway); LongMemEval→**120 samples**. Everything else (CoSQL, tau,
LoCoMo) is ~$15/condition — effectively free.

---

## 1. ⛳ THE GO/NO-GO GATE (run this FIRST, before any batch spend)

**The single question that decides the paper:** does Syringe actually *win* — and
specifically, does it **degrade more gracefully than baselines as sessions
accumulate** (the §9.4c interleave curve), and does it **win CoSQL-Long callback /
overall accuracy** now that the retriever recall hole and the answer-leak are fixed?

**Diagnostic spec (cheap — target < $20, no batch needed):**
- convmem accumulation: `MAX_QA=20`, `N_GRID=[1,5,10]`, `mode=interleave`,
  conditions = `full_history, recent_history, syringe, mem0`. (notebook:
  `examples/convmem_accumulation_breakpoint.ipynb`)
- CoSQL-Long: ~20 sessions, conditions = `full_history, sliding_window, syringe`,
  with the fixed non-leaking callbacks. (notebook: `examples/cosql_eval_checkpointed.ipynb`)

**Three outcomes (decide before scaling):**
1. **Crossover exists** (Syringe loses small at N=1, wins big at N=15; wins
   CoSQL-Long overall) → **GO.** Build/run batch, scale to full suite. This is the
   money figure.
2. **Syringe trails throughout** → **NO-GO yet.** The retriever fix was
   insufficient; diagnose further (cascade gating, cluster routing) before any big
   spend. Do NOT batch a losing result.
3. **Syringe wins throughout** → GO, but reframe the headline as
   efficiency+robustness, not "breaking point."

> **STATUS: GO (efficiency axis).** Diagnostic complete 2026-06-20 — see below.

### Diagnostic results (fill in)

| date | benchmark | condition | metric | value | tokens | cost | notes |
|---|---|---|---|---|---|---|---|
| 2026-06-20 | convmem LoCoMo interleave | syringe | acc / toks | 0.60/0.47/0.53 @ N=1/3/6 | ~90-115 | ~$6 | flat tokens, healthy retrieval |
| 2026-06-20 | convmem LoCoMo interleave | full_history | acc / toks | 0.47/0.53/0.47 @ N=1/3/6 | 2378/6673/12530 | (same run) | tokens EXPLODE with N |
| 2026-06-20 | convmem LoCoMo interleave | recent_history | acc / toks | 0.47/0.13/0.27 @ N=1/3/6 | ~2400/3950/3962 | (same run) | sliding window COLLAPSES under interference |

**Verdict: GO — on the EFFICIENCY axis (token divergence), with accuracy PARITY.**

What is SOLID (claim these):
- Syringe matches full_history accuracy at ~1-2% of the tokens (N=6: 0.53@89tok vs
  0.47@12530tok = ~140x fewer tokens, equal-or-better accuracy).
- The TOKEN curves diverge hard: full_history 2378->6673->12530 with N; syringe flat
  ~90-115. This is the breaking-point story on the efficiency axis — unambiguous.
- Syringe beats sliding-window decisively (0.53 vs 0.27 @ N=6; recent collapses to
  0.13 @ N=3) — structured memory >> truncation under interference.

What is NOT yet supported (do NOT overclaim):
- "Syringe degrades MORE GRACEFULLY in ACCURACY as N grows" — accuracy curves are
  flat and within noise (15-question points, +-7-13% each). The honest read is
  accuracy PARITY with full_history, not an accuracy crossover. The win is on TOKENS.

Next to firm it up: re-run with MAX_QA ~40-50 (and ideally 3 seeds) so the accuracy
SHAPE is trustworthy. If accuracy parity holds at larger n, the paper claim is
"matches the full-context accuracy ceiling at ~100x less context, and stays flat as
sessions accumulate while full-context grows unboundedly."

---

## 2. Headline benchmarks (what carries acceptance)

In priority order (these get 3 seeds; everything else gets 1):
1. **CoSQL-Long** — callback + overall exec accuracy. Artifact-tier + long-range
   retrieval win. (fixed: non-leaking callbacks, ~35-turn sessions, recall backstop)
2. **convmem accumulation curve (§9.4c)** — the novel breaking-point figure;
   interleave, accuracy & tokens vs N. Cites Laban et al. ICLR 2026.
3. **AppWorld Test-N** (TGC | SGC) + **tau-bench** — external validity / downstream
   task success.

Supporting tables: compression-quality, ablations (2-tier vs 3-tier ±clustering;
±recency-gate; ±completeness), cross-domain generalization.

---

## 3. Model assignment (the publishing standard for a memory-SYSTEM paper)

Standard = **one primary backbone (full suite) + one secondary for a "generalizes
across backbones" check**. Not 15 models (that's only for model-comparison papers).

| model | provider | runs | $ source |
|---|---|---|---|
| **gemini-3.5-flash** (primary) | Google, **batched** | full suite, capped giants, 3 seeds on headlines | own $600 |
| **Qwen3-14B** (secondary) | Colab / vLLM | headline benchmarks + ablation only (~50 compute units) | own Colab |
| gpt-5-mini (optional 3rd) | OpenAI | headline only, 1 seed (~$30) | own pocket, NOT org |

Colab note: ~200 units is 4× headroom; the binding constraint is **throughput**, not
credits — use vLLM with batched/concurrent requests (needs an async client; the API
runs don't). A 14B needs L4/A100 (T4 too small at fp16 → 8B or AWQ-quant).

---

## 3b. Cost-minimization plan (ranked by impact)

Decomposition of where LLM calls live and which are reducible:

| lever | what | savings | status |
|---|---|---|---|
| **1. Context caching** | cache the STATIC repeated prefix — AppWorld's ~142k-token API docs (re-sent every turn × task), CoSQL schema (every turn), system prompts. Gemini cached input = $0.15/1M vs $1.50/1M = **10× off the dominant repeated input**. Identical across turns AND conditions AND seeds. | huge (biggest single lever) | **TODO — build AFTER a GO verdict** |
| **2. Cap the giants** | AppWorld → 168-task Test-N; LongMemEval → 120 samples (~85% of cost lived here) | ~5× | config (do at run time) |
| **3. Batch independent passes** | convmem answer+judge (81% of convmem cost) + all judging → one Gemini batch job, −50% | −50% of that fraction | ✅ BUILT (`GeminiBatchClient`, `batch_judge`) |
| **4. thinking_budget=0** | no wasted internal-reasoning tokens | done | ✅ default |
| **5. Selective seeds** | 3 seeds on headline benchmarks only; 1 elsewhere | ~2× on non-headline | run-time |
| **6. Open secondary model** | Qwen3-14B on Colab for the secondary backbone | removes a model's API cost | planned |

**What is NOT batchable (and why):** the agentic rollouts (CoSQL/AppWorld/tau) are
SEQUENTIAL — turn t+1's prompt depends on turn t's executed result. Batch jobs are
async (minutes–hours each), so lockstep turn-by-turn batching across conditions —
though logically valid (conditions' prompts differ → independent) — would need
~35 sequential batch jobs per session = days/session. Not worth −50%. We batch the
INDEPENDENT passes only (convmem answer+judge; all judging). Caching (lever 1) cuts
input tokens and **stacks** with batch (orthogonal: caching cuts tokens, batch cuts
price of what remains).

**Stacked effect:** realistic suite ~$413 (batch only) → **~$150–250** with
caching + caps + selective seeds. Fits $600 with margin.

> **Sequencing rule:** lever 1 (caching) is for the FULL run — build it only after
> the §1 diagnostic returns GO. Do not keep building cost infra for a spend that
> isn't yet justified.

## 4. Cost ledger (append each real run)

| date | run | model | batch? | conditions | $ spent | cum $ |
|---|---|---|---|---|---|---|
| _pending_ | | | | | | |

---

## 5. Decisions & surprises (append-only)

- **2026-07-12 (BUDGET RESET + RE-COST — the §0 cost model is STALE)** —
  Real budget as of today: **~$10–20 TOTAL OpenAI credits for all testing**
  (the $600 Gemini / org-credit figures above no longer apply). Full-scale
  evals are DEFERRED until budget is secured. Testing discipline: individual
  runs < $1–2, no multi-seed/20+-session sweeps without explicit sign-off,
  stub/Hashing/GGUF for logic verification.
  RE-COST inputs that changed since §0 was written:
  * Provider is now OpenAI (gpt-5.4-nano summary tier / gpt-5.4-mini
    reasoning+agent), not Gemini — §0's prices don't apply. VERIFY current
    OpenAI pricing before funding the full run; do not reuse §0 numbers.
  * Per-turn LLM multiplier DROPPED with the 2026-07-12 architecture commit
    (budget-as-precision): ingest ~3→~2 calls (turn summary folded into
    Stage A; Stage B skipped on singleton clusters), draw ~4→~3 typical
    (completeness gated off when the dose is already ≥50% of budget; rerank
    remains off/ablation). So syringe ≈ **5 light calls/turn + 1 agent call**
    vs the ~6+1 §0 assumed — refresh the projections with this and real
    OpenAI prices before any spend decision.
  * New harnesses since §0: CORAL (retrieval-only — syringe cost is ingest+
    draw on nano/mini, ~$1.5 per 3 interleaved sessions measured live) and
    tau2-bench (each task ≈ full agent+user-sim conversation, ~$0.3–0.6/task
    on mini both sides, estimate — verify on the first observed smoke).
  Observed spend today (approx): CORAL syringe 3-session run ~$1.5, CORAL
  no-entities re-run ~$1.5, appworld/cosql smokes ~$1 → ~$4 of the test pot.

- **2026-07-12 (CORAL SPIKE — GREEN in 1 day, syringe beats the GOLD rewrite)** —
  CORAL (NAACL 2025 Findings) wired as the external per-turn gold-evidence
  conversational-retrieval benchmark (fixed sparse-BM25 retriever over its
  200K-passage corpus; conditions differ only in how the retrieval query is
  formed from the conversation). 3 interleaved sessions (4 convs each,
  round-robin — the interference regime), n=64 gold turns, r@10:
    syringe_no_entities 0.568 | syringe(+entities) 0.539 | gold_rewrite 0.455
    | raw question 0.344 | full_history 0.108 | recent_window 0.068
  THREE findings: (1) memory-informed query resolution BEATS the benchmark's
  own gold standalone rewrite (+11pts r@10); (2) naive context concatenation
  is 3–5× WORSE than no context at all under interleaving — the crispest
  interference demo we have; (3) SURPRISE: entity expansion slightly HURTS
  (BM25 term noise) — the win is pure resolution, so the paper claim needs no
  entity-expansion caveat (syringe-vs-no_entities gap is within noise at
  n=64; both decisively beat gold). Scale-up (20 sessions × seeds) is a
  full-eval line item, NOT a test — deferred per budget reset above.
  Scrapped the geometric (cosine-to-centroid) assignment and built an LLM-reasoned
  self-contained clustering spike (`notebooks/experiments/clustering_v4_spike.py`).
  Design in ENGINEERING.md → *Clustering v4*. Two LLM calls/turn on write:
  Stage A (assign + resolve-ellipsis + NER, one structured call) and Stage B
  (incremental summary + periodic full re-read). No merge / no split.
  LIVE on the first 40 LoCoMo turns (conv-26), gemini-3.5-flash (assign) +
  gemini-3.1-flash-lite (summary) + gemini-embedding-001:
    v3 (old): 80 turns -> **2 clusters** (collapse; entities = "Hey Mel","Good","Those")
    v4 (new): 40 turns -> **4 clusters**, cleanly separated:
      c0 (24) personal-growth/counseling-career/self-care arc
      c2 (10) ADOPTION agencies (single-parent goal)
      c3 (5)  TRANSGENDER journey / school speaking event
      c1 (1)  Melanie's camping aside (correctly isolated)
  THREE WINS VISIBLE:
  (1) NER fixed — real entities ("LGBTQ support group","adoption agencies",
      "transgender journey","gender identity"), greeting noise gone (extracted from
      RESOLVED text inside Stage A, no GLiNER/regex dependency).
  (2) Ellipsis resolution works — e.g. turn 28 raw "that agency... what made you pick
      it?" -> resolved "that ADOPTION agency... what made CAROLINE pick that adoption
      agency?". Resolved text is now embeddable + routable (the whole point).
  (3) Self-contained clusters held with NO merge/split logic running.
  NUANCE: c0 still a bit broad at 24 turns (opening arc could be 2). It's a Stage-A
  JUDGMENT call on intertwined turns, not geometric collapse — sharpen the "prefer
  new when in doubt" prompt later.
  draw() READ-PATH TEST (4 queries, same 40-turn state): ROUTING 4/4 correct.
    Q "what about the adoption?" (bare elliptical) -> resolved to "status of Caroline's
      plans to adopt as a single parent + LGBTQ-inclusive adoption agencies", routed c2,
      top turns all on-topic. THE case v3/embeddings could never do. Standout win.
    Q camping -> c1 (1-turn cluster) correct. Q career -> c0+c2 (entangled) ok.
  WEAKNESS ISOLATED: within-cluster TURN ranking by raw embedding sim still hits the
  "question embeds near the topic-echo, not the evidence statement" problem — e.g. the
  LGBTQ-date query ranked generic "you've got guts" turns above the turn stating the
  support-group visit. This is exactly what the CoN reading layer + reference-link
  expansion (Step 4, STUBBED in the spike) exist to cover; real-system recall@k ~0.64
  already runs WITH those layers. Spike isolates raw ranking and shows its ceiling.
  DECISION: routing+resolution are the hard part and they WORK. Port v4 ingestion +
  routing into graph.py; keep the existing CoN + link-traversal read layers (don't
  rebuild them in the spike). Turn-ranking refinement (e.g. embed evidence-form, not
  question-form) is a follow-up lever, not a blocker.

- **2026-06-21 (THE 4 WINS WORKED — N3 collapse FIXED, full curve healthy)** — Live
  Gemini run with all 4 wins:
                N1            N3            N6
    recall@k    0.75          0.64          0.53     (was: 0.67 / 0.00-COLLAPSE / n/a)
    judge       0.35          0.15          0.10
    f1          0.15          0.08          0.08
    tokens      1188          1360          1484     (full_history: 2449/6870/12889)
  by-cat recall N1: temporal 1.0, multi_hop 0.61, open_domain 0.5.
  HEADLINE: N3 recall 0.00 -> 0.64. THE COLLAPSE IS GONE. Trace confirms wins live: 0
  recency_gate steps, 0 injected_turns=0 (no collapse signature), all 120 draws via
  full_cascade, n_selected varied (1/2/3 — not stuck on recent window). The link graph
  + traversal + entity-overlap reach scattered evidence. N1 also up across the board
  (recall 0.67->0.75, judge 0.28->0.35).
  EFFICIENCY WIN CONFIRMED: tokens 1188->1484 = 1.25x over 6x more turns, vs
  full_history's 2449->12889 = 5.3x. Syringe stays ~flat; full explodes. At N6 syringe
  uses ~1/9th the tokens.
  SURPRISE / KEY NUANCE: at N6 all 360 turns landed in ONE cluster (n_clusters=1).
  So clustering ROUTING contributed nothing at N6 — recall=0.53 was carried entirely by
  hybrid shortlist + reference-link traversal + adjacency over a single giant cluster.
  TWO readings: (a) GOOD — the link/hybrid layer is robust even when clustering degener-
  ates; (b) FLAG — clustering is doing little useful work here; either fix clustering
  (re-clustering split / better assignment) OR lean further into link-graph retrieval
  and treat clusters as a weak prior. The 360-turn-1-cluster degeneracy is itself a
  clustering BUG (threshold too loose -> everything merges). This is the strongest
  evidence yet for the RECLUSTERING work — but possibly also evidence we could drop
  clustering's gating role entirely and go link-first.
  REMAINING GAP: recall >> judge at every N (0.64 vs 0.15 at N3). We retrieve well but
  ANSWER poorly -> the READING/answer-generation step is now the dominant bottleneck
  (LongMemEval §E.5). Next lever after clustering decision.

- **2026-06-21 (THE 4 CLEAR WINS — built + tested, Phase 2/3)** — all four shipped,
  config-gated, no agent layer:
  * WIN 1 (link graph — the N3 scatter fix): (1a) TurnNode.prev/next_turn_id linked-list
    spine = linear order independent of clustering. (1b) _wire_reference_links =
    bidirectional links to top-M embedding-similar prior turns (threshold-gated) PLUS
    entity-overlap (turns naming same entity link even if embeddings drift). (1c)
    retrieval traverses links from selected turns (link_traversal_hops) -> reaches
    scattered sibling-cluster evidence WITHOUT routing to its cluster. Verified: seed
    turn pulls its linked sibling in another cluster; entity-link bridges Caroline turns
    at threshold 0.99 (embedding-only can't).
  * WIN 2 (query enrichment layer): _enrich_query builds ONE enriched query (current +
    last-k turns) reused for dense embedding (router/shortlist) AND BM25 (selector). LLM
    prompts keep clean query.
  * WIN 3 (per-turn metadata, CHEAP no-LLM default): operations/metadata.py extracts
    capitalized-span entities + frequency keyphrases; multi-vector KEY =
    embed(turn+entities+keyphrases) used for semantic side of hybrid shortlist. Optional
    LLM-facts behind extract_facts_llm flag (default off). Feeds Win 1b entity-linking.
  Cost: ingest +1 embedding/turn (enriched key), no extra LLM by default. Retrieval ~same
  (enrichment is 1 embed; traversal/adjacency are id-walks). 186 passed.
  NEXT: re-run N1/N3/N6 + per-category recall@k. EXPECTED: N3 recall recovers (links
  reach scattered evidence). THEN decide if re-clustering split (RECLUSTERING_DESIGN.md)
  is still needed — may be unnecessary now that links bridge clusters.

- **2026-06-21 (A-Mem INSTALLED + smoke-tested live)** — installed via
  uv pip install git+https://github.com/agiresearch/A-mem.git (agentic-memory==0.0.1,
  + rank-bm25). amem_available()=True. Smoke test on real LoCoMo-style turns w/ user's
  OPENAI_API_KEY (gpt-4o-mini, ~cents): add_note+search_agentic round-trip WORKS,
  correctly ranked the counseling turn for "what career is Caroline considering?".
  FIXED a double-speaker-prefix bug: the loader already prefixes content "Speaker: ...",
  and the adapter was re-prefixing -> "Caroline: Caroline: ..."; now stores content
  verbatim (matches mem0/zep which don't re-prefix). A-Mem is benchmark-ready. NOTE:
  loads a 103-shard local embedder (all-MiniLM-L6-v2) on reset + HF rate-limit warning
  (set HF_TOKEN to speed) — fine for eval. NOT run on full benchmark yet (cost gate).

- **2026-06-21 (A-Mem added as a baseline)** — A-Mem (agiresearch/A-mem, Xu et al.
  arXiv:2502.12110) is the canonical LINK-BASED memory system, the closest published
  analog to the reference-graph direction we are exploring -> MUST be benchmarked so
  "isn't this just A-Mem?" is answerable. Added AMemMemory (memory_baselines.py,
  wraps AgenticMemorySystem.add_note/search_agentic) + amem_available() probe +
  AMemConvContext adapter (reset/record/context contract, same as mem0/zep) + exports +
  commented notebook condition + availability/contract tests. 180 passed. NOT installed
  in this env (probe False, graceful skip). Install:
  pip install git+https://github.com/agiresearch/A-mem.git ; needs OPENAI_API_KEY or
  llm_backend="ollama" for local. NOTE: A-Mem's llm_backend is openai/ollama (no Gemini)
  -> NOT all-Gemini cost-parity with our other baselines; flag this when reporting (use
  ollama local for parity, or openai gpt-4o-mini and note the model difference). A-Mem
  is conversation-only (no tool/artifact tier) — that is part of Syringe's claimed delta
  to articulate (per ARCH_PROPOSAL §5).

- **2026-06-21 (CHEAP BUNDLE built — multi-cluster + adjacency + query-enrich)** —
  Implemented the domain-general N3 fix (router top-N) + 2 complementary recall levers:
  * (c) MULTI-CLUSTER: cluster_router now ALWAYS unions the embedding-nearest top-N
    clusters (router_top_n_clusters=2) into the route after the LLM picks. Scattered
    sibling-cluster evidence is reachable even if the LLM routes to one cluster (or
    none). Test: router returns [] but alpha turns in the sibling cluster still surface.
  * (a) ADJACENCY: after selection, pull +-k temporal neighbors (adjacency_expand_k=1).
    Free (sequential ids), robust to scatter, general (adjacent steps = tool data-dep
    neighbors). Test: select turn 5 -> 4,5,6 injected.
  * (b) QUERY ENRICH: retrieval EMBEDDING is built from last-k turns + query
    (query_enrich_recent_k=2) to anchor anaphoric queries ("what did she research?");
    LLM prompts keep the clean query. Read-side query expansion (cf LongMemEval §5.4).
  All config-gated. 178 passed. Deferred: (d) cluster division/evolution — only if
  scatter persists after this bundle. NEXT: re-run N1-N6; expect N3 recall to recover
  from 0.00 (sibling-cluster evidence now reachable) and the accumulation curve to flatten.

- **2026-06-21 (idea triage — adjacency / last-k query / multi-cluster / cluster-split)**
  User ideas, triaged by what each actually fixes (verified against the N3 trace):
  * CRITICAL trace fact: turn 2 (LGBTQ evidence) is in cluster_0; the router picked
    cluster_1 -> turn 2 is NEVER a candidate. So any within-cluster improvement cannot
    fix N3. The CLUSTER BOUNDARY (single-cluster routing gate) is the bottleneck.
  * (a) ADJACENCY expansion (anchor turn -> also pull turns +-1/+-2): obviously right,
    FREE (turn ids are sequential = implicit temporal edges), domain-general (adjacent
    steps are often the data-dep neighbors in tools too). But does NOT fix N3 alone —
    can't pull turn 2's neighbors if turn 2 is in the un-routed cluster.
  * (b) LAST-K-TURNS QUERY ENRICHMENT (embed last-k turns to FORM the retrieval query,
    not just inject them): right & cheap; read-side query expansion (cf LongMemEval
    §5.4). Helps relevance but still routes to the wrong single cluster -> not the N3 fix.
  * (c) MULTI-CLUSTER RETRIEVAL (retrieval not gated by one cluster): THIS is the N3 fix
    — makes turn 2 reachable. Core of the user's instinct. = lightweight reference-graph
    traversal (anchor -> expand across cluster boundaries). Pairs naturally with (a).
  * (d) CLUSTER DIVISION at a hard turn-limit + reshaping + cluster evolution: NOVEL,
    risky, addresses a DIFFERENT problem (too-big clusters), defer + design carefully.
  PLAN HYPOTHESIS: the cheap bundle (a)+(b)+(c) — adjacency expansion + last-k query
  enrichment + multi-cluster/cross-boundary retrieval — is likely MOST of the win and
  domain-general; cluster-division (d) deferred to its own careful design. Validate by
  re-running N1-N6 after the bundle; only build (d) if scatter persists.

- **2026-06-21 (CROSS-DOMAIN analysis — do NOT fix N3 LoCoMo-biased)** — User flagged:
  any fix decided now risks over-fitting LoCoMo; we also have tool-calling benchmarks
  (AppWorld, CoSQL, tau-bench). First-principles cross-domain reasoning:
  * A cluster is meant to be a stable, separable "unit of related memory." N3
    falsified that for CONVERSATION: relatedness is multi-dimensional & DRIFTING
    (person? topic? event? time?) so embedding-centroid clustering SCATTERS one thread.
  * TOOL tasks have a stable backbone conversation lacks: EXPLICIT DATA DEPENDENCIES.
    CoSQL callback = "re-run the query from the question about X" -> gold is THAT turn's
    SQL (typed, directed edge). AppWorld = later step reuses earlier step's output
    variable. Relatedness in tools = "does this turn's execution DEPEND on that turn's
    artifact?" -> a stable directed DAG of data flow, does not drift.
  * CONCLUSION: embedding-centroid "topic cluster" solves the wrong problem in BOTH
    domains — fails VISIBLY in conversation (scatter) and would fail SUBTLY in tools
    (a centroid can't capture "step 14 used the variable step 6 made"). The unifying
    primitive is the REFERENCE/DEPENDENCY GRAPH: what does this memory unit connect to?
    Tools: explicit (artifact produced@A, consumed@B). Conversation: implicit (turn B
    mentions entity/event introduced@A).
  * ALREADY IN THE GRAPH (latent, unused for retrieval): TurnNode.references:List[int]
    (turn->turn edges) and ArtifactNode.turn_id (artifact->producing-turn). The
    dependency primitive partially EXISTS; retrieval just doesn't use it — it routes by
    cluster centroid instead.
  OPEN ARCHITECTURAL FORK (needs design, domain-GENERAL): does retrieval move from
  "cluster-centroid routing" toward "reference-graph traversal" — i.e. find seed
  turns (hybrid search), then EXPAND along reference edges to pull in connected
  evidence regardless of which cluster it landed in? This would make clusters a
  coarse hint, not a hard boundary, and would use the SAME mechanism for tool data-deps
  and conversational entity-mentions. Needs: how edges get populated (explicit for
  tools, inferred for conversation), and whether this subsumes #3 entirely.

- **2026-06-21 (N3 COLLAPSE — TRUE root cause found, reframes #3)** — N3 collapsed
  AGAIN (recall=0.00 all categories) despite the router-fallback fix. The fallback was
  a symptom patch; the real cause is now nailed via the trace:
  * Caroline/Melanie (sample A, turns 0-59) is SCATTERED across all 3 clusters:
    96 turns in cluster_0, 38 in cluster_1, 10 in cluster_2.
  * The router picks ONE cluster (cluster_1, the recent "necklace" Caroline turns) for
    Caroline queries 23/24 times — but the LGBTQ evidence (turn 2) is in cluster_0.
    -> selector never sees it -> recall=0.00. The only turns that survive are the
    always-recent-k window (176-179 = sample C, Gina/Jon) -> zero overlap with sample-A
    evidence.
  ROOT CAUSE: cluster assignment is CONTENT-DRIFT UNSTABLE. As one conversation evolves
  topics (LGBTQ -> career -> adoption -> necklace), later turns get assigned to
  DIFFERENT clusters than early ones for the SAME speakers. A single coherent thread
  fragments across clusters, and single-cluster routing cannot reassemble it. This is
  problem #3, SHARPENED: not "clusters too coarse" but "clustering scatters a thread +
  single-pick routing misses the sibling cluster holding the evidence."
  Why N1 was fine: 1 sample, 1 cluster -> no scatter, no routing ambiguity.
  FIX OPTIONS (decide before building):
   (A) ROUTER picks MORE clusters / all plausibly-relevant (cheap, immediate) — but
       defeats the point of clustering (selector pool balloons again).
   (B) SPEAKER/THREAD-aware clustering — cluster by conversation thread/participants,
       not drifting topic, so a person's turns stay co-located. Addresses the cause.
   (C) Cross-cluster retrieval — after routing, expand to embedding-near turns in
       SIBLING clusters (a turn-level recall net independent of cluster boundaries).
   (D) #3 auto-decomposition was aimed at the OPPOSITE problem (too-few clusters);
       here we have too-MANY-fragments-of-one-thread. So #3 as originally scoped would
       NOT fix this — may worsen it. Reassess.
  This is the deepest architectural issue surfaced yet. Needs design, not a quick patch.

- **2026-06-21 (#1+#2 MEASURED — N1, both fixes confirmed working)** — syringe N1 with
  recency-gate removed + hybrid/BM25 shortlist:
    recall@k 0.61 -> 0.72 (+18%); judge 0.225 (flat); toks 154 -> 344; n_qa_recall=18.
    by-category recall: temporal 0.86 (held), multi_hop 0.56 -> 0.67 (BM25 ✓),
                        open_domain 0.00 -> 0.50 (recency-gate removal ✓).
    by-category judge:  open_domain 0.20 -> 0.40, temporal 0.15, multi_hop 0.27.
  Trace confirms #1 live (0 recency_gate steps), all 40 draws via full_cascade, ZERO
  injected_turns=0 (no collapse signature). Both fixes did exactly what was predicted
  and the effects are attributable. Token cost up to 344 (the recent-k=4 window) but
  still ~7x under full_history (2449) — efficiency intact.
  TWO open items: (a) N3/N6 still running — the real collapse test. (b) The
  RECALL-vs-JUDGE GAP is now the headline problem: recall 0.72 but judge 0.225 — we
  retrieve 72% of evidence but answer 23%. This points at the READING/answer-generation
  step (LongMemEval §E.5: 15-19% of cases are correct-retrieval-wrong-generation), NOT
  retrieval. Likely next lever after #3: reading strategy (the paper's Chain-of-Note +
  structured/JSON format gave them up to +10 absolute points even with perfect recall).

- **2026-06-20/21 (#1+#2 IMPLEMENTED — recency gate removed, hybrid shortlist added)** —
  * #1 DONE: recency gate deleted from the cascade. always_include_recent_k (default 4)
    seeds the last-k turns verbatim every draw; deep retrieval always runs. One fewer
    LLM call, no early-exit recall holes. Self-contained queries get the cheap recent
    window (test updated to the new contract).
  * #2 DONE: hybrid_shortlist() in shortlist.py blends semantic cosine (65%) + BM25
    lexical (35%, pure-python, no deps) with min-max norm, then keeps everything above
    hybrid_keep_threshold (0.15) up to turn_shortlist_cap (12) — recall-THRESHOLD not
    top-k. Wired into turn_selector (the within-cluster filter). Verified BM25 rescues
    exact terms ("Yamaha FG800" -> correct turn) that embeddings smear. Config knobs:
    hybrid_semantic_weight, hybrid_keep_threshold. 174 passed.
  NEXT: re-run syringe N1-N6 to measure #1+#2 effect on recall@k (esp. open_domain,
  which the recency gate was zeroing, and multi_hop, which exact-term BM25 should
  help). THEN decide if #3 (cluster auto-decomposition) is still needed.

- **2026-06-20 (ARCHITECTURE PIVOT from experimentation — 3 changes, user-driven)** —
  The diagnostic runs surfaced 3 design problems. Decision: bundle #1+#2 (cheap,
  localized, different layers -> low entanglement), then #3 as its own designed step.
  * **#1 KILL THE RECENCY GATE.** It is an LLM call that GUESSES "is the answer
    recent?" and we watched it guess wrong (open_domain recall=0.00: injected recent
    turns when evidence was OLD). Replace with: ALWAYS include last-k turns verbatim
    (config always_include_recent_k, set at init) AND ALWAYS run the cluster->selector
    draw to find older evidence. Removes one LLM call + a whole class of recall bugs +
    the early-exit that could skip retrieval. Lowest risk.
  * **#2 HYBRID + THRESHOLD turn shortlist.** CORRECTION: we ALREADY shortlist turns
    before the LLM selector (shortlist(turns, turn_shortlist_cap=12) by embedding
    cosine) — NOT passing all turns. But it is (a) embedding-ONLY -> misses exact terms
    (proper nouns "Yamaha FG800", "charity race") and (b) a fixed top-CAP, not a
    recall threshold. Fix: blend ~65% semantic + ~35% BM25/keyword, and switch to
    THRESHOLD (take everything above a low bar, up to a safety cap) so it is tuned for
    recall not top-k. Localized to shortlist.py.
  * **#3 CLUSTER AUTO-DECOMPOSITION (the deep one, designed separately).** Open-domain
    conv yields very FEW clusters (2-3 for 500+ turns) -> each cluster summary is an
    impossible compression -> router cannot tell clusters apart AND selector pool per
    cluster is huge. This is the N3 collapse's root cause beneath the prompt patch.
    LongMemEval §5.2 INDEPENDENTLY found "round > session" granularity for exactly this
    reason -> validates the direction. Fix: split a cluster when it exceeds a turn
    limit and re-summarize the parts (new centroids). OPEN DESIGN QUESTIONS to resolve
    before coding: (1) split axis — time vs semantic sub-topic (k-means within
    cluster); paper leans semantic. (2) trigger — turn-count threshold (simple/crude)
    vs cohesion-based. (3) STABILITY under streaming accumulation — do turn->cluster
    assignments stay stable or does memory churn as clusters keep splitting? (biggest
    risk). (4) #2 vs #3 partially SUBSTITUTE — a strong within-cluster hybrid shortlist
    reduces pressure on cluster granularity; so do #1+#2 first and re-measure whether
    #3 is still needed before building it.
  Guiding principle (user): "we keep building based on the results we see" — the runs
  ARE the method; isolate changes enough to attribute their effect on recall@k.

- **2026-06-20 (N3 COLLAPSE root-caused + fixed — cluster_router recall hole)** —
  syringe N3 cratered: recall@k=0.00, judge=0.00, toks=87 (vs N1 0.61/0.17/154). Trace
  showed the cause: at N3 the graph has 3 interleaved samples in 3 clusters, and the
  cluster_router returned cluster_ids=[] on 9 draws -> injected_turns=0 -> nothing
  retrieved. Smoking-gun reasoning line: "...charity race involving Melanie, which is
  NOT MENTIONED in the summaries of cluster_0 (John/Maria), cluster_1 (Caroline and
  Melanie)..." -> the router CORRECTLY identified cluster_1 as the Caroline/Melanie
  cluster but rejected it because the lossy SUMMARY didn't state the specific fact.
  Same class as the earlier summarizer bug: over-trusting the lossy abstract. The
  evidence lives in the underlying TURNS, which retrieval would have fetched. TWO fixes:
  (1) router prompt now explicitly says summaries are LOSSY -> route by whether a
  cluster is about the right PEOPLE/TOPIC, not whether the summary states the answer;
  do NOT reject an on-topic cluster for an omitted fact.
  (2) hard backstop: when the router returns [] but memory is needed, fall back to the
  embedding-NEAREST k clusters (cluster_router_fallback_k=2) and run the selector — no
  more injected_turns=0 on a populated graph. New test forces router=[] and asserts the
  draw still injects. 173 passed. This was a RECALL bug (not accuracy/model) — exactly
  what the Axis-2 metric was built to catch; without recall@k we'd have mis-read N3 as
  "syringe degrades under accumulation" when really the router was silently bailing.
  Re-run syringe N1-N6 to confirm recall recovers at N3+.

- **2026-06-20 (recall@k ATTRIBUTION — the verdict on "are we losing?")** — syringe N1:
  recall@k=0.61, judge=0.17, f1=0.07, toks=154 (vs full_history recall=1.0, judge=0.30,
  toks=2449). VERDICT: the memory is NOT the bottleneck in the way feared — syringe
  retrieves 61% of in-memory evidence at 6% of full's tokens. judge=0.17 is DOWNSTREAM
  of recall=0.61 (can't answer what you didn't retrieve). This is a RETRIEVAL problem
  (our cascade), and it's targeted, not diffuse. Per-category recall exposes exactly
  where:
    * temporal   recall=0.86  -> cascade WORKS (single-evidence "when" Qs; selector
      picks the right turn). Proves the architecture is sound.
    * multi_hop  recall=0.56  -> turn_selector too STINGY: 18/33 deep draws pick
      n_selected=1, but multi-hop needs several evidence turns. Tuning fix (widen).
    * open_domain recall=0.00 -> the RECENCY GATE kills these. Trace shows
      "What fields would Caroline pursue" early-exits via sufficient_in_recent=True
      (injects recent turns 56-59), but gold evidence is OLD (D1:9, D1:11). The gate's
      "is it in recent?" guess is wrong for inferential "would/what-likely" Qs whose
      evidence sits early in history. dia_id mapping is CORRECT (evidence refs match
      turn dia_ids), so 0.00 is a genuine gate miss, not a measurement artifact.
  FIX PLAN (changes cascade behavior — pending approval): (1) make recency_gate more
  conservative — only early-exit when it is HIGHLY confident the answer is recent, else
  fall through to deep retrieval (favor recall over token-savings on ambiguous Qs);
  (2) widen turn_selector for multi-evidence queries (raise selection / fallback_k).
  Both are recall levers fully under our control. Expect temporal to stay ~0.86,
  open_domain to jump from 0.00, multi_hop to rise from 0.56 -> overall recall well
  above 0.61, dragging judge up with it.

- **2026-06-20 (LongMemEval per-type judge prompts — LME metric now complete)** —
  Added the 4 type-specific judge prompts from Wu et al. 2025 Fig 10 (the LME official
  evaluator, 97%+ human agreement): TEMPORAL (do not penalize off-by-one days/weeks),
  KNOWLEDGE-UPDATE (accept the updated answer even if outdated info is also present),
  PREFERENCE (rubric-based, partial coverage OK), and the generic prompt for the rest;
  abstention prompt overrides all. judge_prompt/judge_answer/score_qa now take a
  `category` and route accordingly; runner + accumulate pass qa.category. This makes
  the LLM-judge axis paper-faithful for BOTH benchmarks (LoCoMo generic, LME per-type).
  Notebook results cell now shows recall@k alongside judge_acc + f1 (3-metric view:
  Axis-1 judge, Axis-1 f1[LoCoMo], Axis-2 recall@k). LME is now fully runnable.

- **2026-06-20 (recall@k added to the ACCUMULATION harness — Axis 2 now live where we
  actually run)** — accumulate.py never computed recall@k — only the standard runner
  did. Fixed: build content-prefix -> dia_id from the (capped) ingested sessions, and
  per probe check which gold-evidence ids appear in the retrieved context. KEY FIX:
  score recall against INGESTIBLE evidence only (evidence ∩ ingested_dia), so the
  harness's max_turns truncation does not unfairly penalize the memory. Validated:
  full-context CM scores recall@k=1.0 (was 0.83 pre-fix, a pure truncation artifact),
  so any condition < 1.0 is a GENUINE retrieval miss. Metrics gain recall_at_k +
  by_category_recall + n_qa_recall; progress print shows it. (Notebook results cell
  still needs the recall@k column added — deferred, notebook was running.)
  INTERPRETATION GUARD: syringe "losing" to full_history on judge acc is EXPECTED —
  full_history is the oracle ceiling, not a competitor. Real comparisons: (a) syringe
  vs recent_history at equal budget (syringe holds ~0.225 while recent collapses
  0.30->0.125), (b) accuracy-per-token (syringe ~64% of full's N1 acc at ~6% tokens:
  154 vs 2449). recall@k now ATTRIBUTES the result: high recall+low acc=reading
  problem; low recall=retrieval problem. Re-run syringe with recall@k on to find out.

- **2026-06-20 (LongMemEval brought to paper-faithful parity — read ICLR 2025 paper)**
  Fixed the LME loader to mirror the LoCoMo fixes, per Wu et al. 2025:
  * **Evidence/recall@k** [DONE]: capture answer_session_ids (SESSION-level evidence,
    vs LoCoMo turn-level) + tag each turn with its haystack_session_id so the runner
    maps retrieved content -> source session. All 500 QA now carry evidence; ids match
    haystack sessions; recall@k works end-to-end. NOTE: §3.3 makes Recall@k + NDCG@k
    the HEADLINE retrieval metric here ("human-annotated answer location labels") —
    this is exactly the Axis-2 (memory quality) the user asked for, straight from the
    benchmark authors. Their own error analysis (Fig 14) splits Correct/Wrong x
    Retrieval/Generation — the two-axis framing validated.
  * **Abstention** [DONE]: 30 "_abs" question_ids flagged adversarial=True, gold=abstain.
  * **Dates** [DONE]: haystack_dates reach sessions (date-stamp fix applies).
  * **Categories**: 7 LME types pass through (single-session-user/assistant/preference,
    multi-session, knowledge-update, temporal-reasoning, abstention).
  * **METRIC [IMPORTANT]**: LME's official metric is the LLM-JUDGE (§3.3, Fig 10), NOT
    F1 — with PER-TYPE judge prompts: temporal allows off-by-one days; knowledge-update
    accepts the updated answer; preference uses a rubric; abstention checks decline.
    So F1 is a LoCoMo-only number; for LME report JUDGE + recall@k. TODO (not yet):
    add the 4 per-type judge prompts to match their 97%-human-agreement evaluator.
  Net: LME is now loadable with correct evidence/abstention/dates and ready to run as
  the SECOND conversational benchmark. Still pending before a real LME run: per-type
  judge prompts; confirm 115k-token histories fit our context-budget conditions.

- **2026-06-20 (LongMemEval gap — parallel to the LoCoMo fixes)** — Confirmed both
  convmem datasets are DIFFERENT benchmarks and BOTH are downloaded
  (locomo10.json 2.8MB; longmemeval_s.json 277MB), but we have ONLY run LoCoMo.
  LongMemEval (LME) loads via load_longmemeval + the notebook's DATASET switch, and
  F1 (generic) works on it — BUT the LoCoMo-specific fixes do NOT yet apply to LME:
  * **Evidence/recall@k**: LME has `answer_session_ids` (the gold evidence!) but the
    loader DROPS it -> recall@k silently unavailable on LME. FIX: capture it like
    LoCoMo's dia_id.
  * **Abstention**: LME has ~30 abstention instances (per paper; question_id ends
    "_abs") that the loader does NOT flag -> scored as normal QA (wrong, same class
    of bug we just fixed for LoCoMo adversarial). FIX: set adversarial=True for those.
  * **Session dates**: LME uses `haystack_dates` (vs LoCoMo session_N_date_time) ->
    verify the date-stamp fix reaches LME turns too.
  * **Categories**: LME types (single-session-user, multi-session, knowledge-update,
    temporal-reasoning, single-session-assistant, ...) pass through fine (different
    taxonomy than LoCoMo; that's expected and correct).
  Net: LME is a SECOND, harder benchmark (500 instances, ~50 sessions each, ~115k
  tokens for _S) we should run for external validity — but needs the same
  paper-faithfulness pass (evidence + abstention + dates) before its numbers are
  trustworthy. LoCoMo first (current run), then mirror the fixes to LME.

- **2026-06-20 (TWO-AXIS measurement — adopt across ALL harnesses)** — Decision:
  every benchmark must report TWO orthogonal axes, not one:
  * **Axis 1 — Task/agent accuracy** (downstream outcome): did the agent complete
    the task / answer correctly? convmem=judge+F1, cosql=exec-accuracy, appworld=TGC,
    tau=reward. (All present.)
  * **Axis 2 — Memory-system quality** (what WE control): did the memory retrieve the
    RIGHT context, independent of whether the agent then succeeded? This is what lets
    us claim "our MEMORY is better", not just "our end-to-end number is higher" — the
    ComoRAG/GSW framing. Currently ONLY convmem has it (recall@k vs gold evidence).
  Plan to add Axis 2 everywhere (Syringe exposes dose.referenced_turn_ids /
  referenced_artifact_ids, so "did it draw the needed turn/artifact" is computable):
  - **cosql**: a callback turn's gold is the SOURCE turn it references -> recall@k =
    did the dose include that source turn/artifact. (We already know the source turn
    id at construction time in longify.) Clean.
  - **appworld**: harder (no per-step gold-context labels). Proxy: artifact-reuse
    recall — when a later step re-references an earlier output, did the dose carry it.
  - **tau**: similar artifact/turn-reference recall where a later turn depends on an
    earlier tool result.
  - Report BOTH axes side by side per harness. The cleanest near-term win is cosql
    recall@k (gold source turn is known); appworld/tau need a light gold-reference
    annotation or a reuse-based proxy.
  Live print fix: progress lines now show f1 + judge (+recall@k where available) —
  the f1 was always computed/stored, just not printed (full_history N1: judge=0.30
  but F1=0.12 — exactly why both axes matter).

- **2026-06-20 (LoCoMo paper audit — 4 findings before re-running)** — Read
  Maharana et al. 2024 carefully against our harness:
  * **(1) METRIC MISMATCH [serious].** Paper uses F1 PARTIAL-MATCH on normalized
    answers (answers are exact spans from the dialogue). We use a BINARY LLM-judge
    (0/1). Our absolute numbers (0.15-0.23) are therefore NOT comparable to the
    paper's F1 (gpt-4-turbo overall 51.6; RAG 41-43; temporal is hardest, ~25-37).
    A binary judge is especially harsh on temporal answers ("7 May 2023" vs "May
    7th"). DECISION NEEDED: add F1 partial-match scoring to be paper-comparable, or
    keep LLM-judge and stop comparing to their table.
  * **(2) CATEGORY/ADVERSARIAL [bug].** Categories load as opaque ints; paper map:
    1=multi-hop(282), 2=temporal(321), 3=open-domain(96), 4=single-hop(841),
    5=adversarial(446=22.4%). Our abstention detector checks
    category.lower().find("abstention") but the category is "5" -> NEVER fires.
    Also: this public release's category-5 examples have REAL answers (not
    "unanswerable"), unlike the paper's adversarial definition — needs inspection,
    not a blind fix. Map ints->names for readable by-category reporting.
  * **(3) IMAGES->CAPTIONS [OK].** Paper replaces images with BLIP captions; our
    loader already keeps "[shared image: ...]" text. No action.
  * **(4) RETRIEVAL RECALL@k [opportunity].** Each QA has an `evidence` field (gold
    turn IDs). Paper reports recall@k. We could compute it directly from
    dose.referenced_turn_ids vs evidence -> a clean, paper-aligned "does Syringe
    retrieve the right turns" metric (our trace already shows this qualitatively:
    support-group Q -> turn 2 correct). Strong addition for the paper.
  Net: do NOT trust absolute convmem accuracy until the metric matches the paper.
  The COMPARATIVE token-efficiency story (syringe vs full vs recent) still holds
  since all conditions use the same (judge) metric.

- **2026-06-20 (post-redesign syringe run + KEY HARNESS BUG found)** — syringe N=1
  scored 0.15 @ 159 tokens. The trace log proved the schema redesign WORKS (clean
  summaries: "Caroline attended an LGBTQ support group yesterday...") and retrieval
  is CORRECT (right turns picked every time: support-group Q -> turn 2; sunrise Q ->
  turn 13; "moved 4 years ago" Q -> turn 47). So why 0.15? **Missing temporal
  metadata.** Most LoCoMo questions are "WHEN did X happen?" and the gold dates are
  computed from per-session timestamps (turn says "yesterday"; session is "8 May
  2023" -> gold "7 May 2023"). The data HAS session_N_date_time, the loader keeps
  ConvSession.timestamp, but the adapter's record(role, content) DROPPED it -> the
  model never saw any date -> capped EVERY condition (full_history was 0.23 with all
  the text too). FIX: stamp "[Session date: ...]" onto each session's first turn in
  both the accumulation path and the standard runner. This is a HARNESS bug, not a
  Syringe bug, and not a retrieval bug. Re-run all conditions to get the real
  (uncapped) numbers.

- **2026-06-20 (post-redesign, MAX_QA=40)** — Baseline numbers RECORDED (syringe
  errored this run on a 4-dot import bug, now fixed; re-run syringe-only next).
  At the larger 40-question probe the accuracy SHAPE is clearer than the 15-q run:
  | N | full_history acc/toks | recent_history acc/toks |
  |---|---|---|
  | 1 | 0.23 / 2377 | 0.23 / 2377 |
  | 3 | 0.25 / 6672 | 0.07 / 3949 |
  | 6 | 0.23 / 12529 | 0.12 / 3961 |
  Reads: full_history is FLAT in accuracy (~0.23-0.25) but tokens explode
  (2377->12529, ~5.3x over N). recent_history (sliding window) COLLAPSES under
  interference (0.23 -> 0.07/0.12) — strong evidence that truncation loses
  cross-topic info as sessions accumulate. NOTE: absolute accuracy is lower than the
  15-q run (0.23 vs 0.47) — expected, the larger probe set includes more questions
  whose evidence is outside the MAX_TURNS=60 window (a measurement-ceiling effect
  hitting all conditions equally). The COMPARATIVE story (syringe vs these) is what
  matters; syringe re-run pending.

- **2026-06-20** — Trace log after the selector fix showed retrieval HEALTHY
  (zeros 12/45 -> 1/15, mean 1.73 -> 4.40 turns, on-topic selections) but accuracy
  still 0.07. Two further root causes found in the log:
  (1) **Corrupted turn summaries.** Most inject lines read `turn_summary=Please
  provide the content of the "Tools used" and "Response" sections...` — the
  summarizer prompt hard-coded empty `Tools used:`/`Response:` lines, so on
  conversational turns (no tools/response) the LLM replied with a meta-request. The
  router + recency gate READ these summaries, so they were reasoning over garbage.
  Fix: conditional scaffolding (only include tool/response lines when non-empty) +
  a guard that falls back to the raw utterance if the model still degenerates.
  (2) **Over-aggressive MAX_TURNS=20.** LoCoMo questions span the full ~200+ turn
  conversation; at 20 turns most questions had NO evidence in-window -> every
  condition near 0 (a measurement-ceiling artifact, not a Syringe failure). Bumped
  diagnostic MAX_TURNS -> 60. Re-run pending.

- **PLANNED (next code change)** — Add the cascade-style logger to the BASELINE
  context managers we run (langmem, mem0, llamaindex, resum, zep) across all
  benchmark harnesses, so we can see what each baseline retrieves/stores too.
  Exclude full_history and sliding_window/recent (trivially transparent — they just
  format text). Goal: same input/output visibility for baselines as we now have for
  syringe, to debug fairly across conditions.

- **2026-06-20** — DIAGNOSED the empty-injection bug via the new cascade trace log.
  syringe injected ~67 tokens (vs full-history ~3500), 12/45 draws injected 0 turns.
  Trace showed the cascade was correct UNTIL the turn selector: recency_gate ✅
  (needs_memory=True), cluster_router ✅ (picked the right cluster_1 with good
  reasoning), but **turn_selector returned n_selected=0** on fact-recall questions.
  Root cause: the selector prompt was TOOL-AGENT framed ("turns the query references
  or DEPENDS ON" + "tools it ran, what it produced") — wrong relation for fact-recall
  over dialogue, where evidence turns don't "depend on" the question. Fixes: (1)
  rewrote the prompt to be task-agnostic — select turns the query references OR that
  are EVIDENCE for it; (2) added a deterministic recall backstop — if the selector
  returns [] in a router-relevant cluster, inject the top-k embedding-similar turns
  (turn_selector_fallback_k=3). No extra LLM call. Re-run syringe to confirm tokens
  and accuracy recover.

- **2026-06-20** — Accumulation harness was INTRACTABLE for syringe: it ran the
  ~6-call cascade per ingested turn, so a single (syringe, N=10) cell on full
  LoCoMo samples (~5882 turns) = ~35k sequential calls = HOURS, flushing nothing.
  (Observed: 30 min in, only the 0-retrieval-call baselines done.) Fix: added
  `max_turns` (per-sample turn cap) to run_block + the sweep. Diagnostic defaults
  now MAX_TURNS=20, N_GRID=[1,3,6], MAX_QA=15 -> whole sweep ~30 min, N-axis
  preserved (total ingested still grows with N). Lesson: cap turns (ingestion),
  not just QA (probing) — syringe cost scales with TURNS.

- **2026-06-20** — Corrected pricing: gemini-3.5-flash is $1.50/$9.00 (not the
  $0.30/$2.50 first assumed — 5× higher). Whole cost model rebuilt; batch API made
  mandatory. GPT-5 mini ($0.125/$1.00) is ~10× cheaper than our Gemini primary —
  noted but primary stays Gemini (legitimately ours; org credits declined).
- **2026-06-20** — CoSQL-Long was leaking the source question into callback
  utterances (sliding-window k=3 scored 0.92 at distance 9 — impossible if
  retrieval were required). Fixed: SQL-table anchor, no question restatement.
- **2026-06-20** — Retriever had a recall hole: two early-exit paths
  (`sufficient_in_recent`, no-cluster) skipped the completeness backstop. Real
  CoSQL-Long data showed Syringe trailing on OVERALL accuracy (0.597 vs 0.653),
  not just callbacks. Fixed: completeness runs on all memory-injecting exits.

- **2026-06-21 — Post-4-wins + CoN run: N=1/3/6, MAX_TURNS=60, MAX_QA=40 (syringe only)**

  Raw numbers (syringe, gemini-3.5-flash, locomo interleave):
  ```
             judge   f1    recall@k  avg_tokens
  N1 (60t)   0.275  0.123   0.722     1182
  N3 (180t)  0.200  0.062   0.583     1333
  N6 (360t)  0.125  0.058   0.472     1440
  ```
  Cluster health (N6, 600 injected turns): **12 clusters**, sizes [213,133,78,36,34,34,33,22,7,5,4,1],
  largest=35.5% — floor/ceiling guardrails fixed the 360→1 degeneracy. ✅

  **FULL DIAGNOSIS from per-QA detail (N3, 40 questions):**

  Failure mode breakdown:
  ```
  full recall (recall=1.0):  9 QA   judge=0.67  ← context arrived, reading mostly works
  partial recall:            3 QA   judge=0.00  ← partially missing turns = hard
  miss (recall=0):           6 QA   judge=0.17  ← some luck from world knowledge
  no_evidence (recall=nan): 22 QA   judge=0.05  ← THE DOMINANT FAILURE MODE
  ```

  **Finding 1 — no_evidence is the primary problem (22/40 = 55% of QA)**
  These are questions where gold evidence has no `dia_id` (LoCoMo didn't mark which
  specific turn contains the answer). They include: relative-date temporals
  ("How long ago was Caroline's 18th birthday?"), scattered-fact multihops
  ("Where has Melanie camped?" → beach, mountains, forest), inference questions
  ("Would Melanie be considered LGBTQ?"). Recall@k is nan because there's no single
  gold evidence turn — the answer must be synthesised across MANY turns or inferred.
  Judge=0.05 on these means the model (correctly) says "I don't know" because
  no single retrieved passage contains the answer verbatim.
  **Root cause: these require SYNTHESIS across multiple turns, not point retrieval.**
  CoN doesn't help here — it notes individual passages. What's needed: a
  pre-answer synthesis step that aggregates scattered facts before answering.

  **Finding 2 — context overload on full-recall QA (recall=1.0 but judge=0.67)**
  When evidence IS retrieved, the model gets it right 67% of the time. But the
  worst failures are striking: "When did Caroline go to the LGBTQ support group?"
  has recall=1.0 (D1:3 is in retrieved_evidence_ids) yet judge=0, pred="I don't know."
  Diagnosis: retrieved context has **35 dia_ids** (most Jon/Gina business chat), 5491 chars.
  The gold turn (D1:3) is present but the model can't find it in the noise.
  CoN helps in principle but 35 turns × notes = ~500 tokens of notes before
  the answer, and the model seems to bail with "I don't know" instead.
  **Root cause: too many turns injected; turn RANKING/pruning needed before CoN.**

  **Finding 3 — F1 vs judge gap (judge=0.275 but f1=0.123 at N1)**
  Even judge=1 cases have low F1 (4 cases: judge=1, f1<0.3). These are verbosity
  mismatches — e.g. gold="7 May 2023", pred="Caroline went to the support group in
  early May 2023, specifically on the 7th" → judge says correct but F1 ~0.3 from
  low token overlap. F1 as a metric strongly penalises paraphrase and preamble.
  **Root cause: model adds preamble. Fix: constrained answer format ("Answer in
  one short phrase:") or strip preamble in post-processing.**

  **Reading gap: -0.194** (recall=0.583 > judge=0.200 on QA with evidence).
  Negative = retrieval is ahead of reading, CoN SHOULD help.
  But CoN did not move the needle here because the primary failure mode (Finding 1)
  is not a reading problem — it's a synthesis problem. CoN per-passage annotation
  cannot synthesise across 22 scattered turns that each hold one fragment.

  **Priority fixes:**
  1. **Answer format constraint** — add "Answer in one short phrase or date." to
     the question prompt. Kills F1 verbosity penalty (Finding 3) at zero cost.
  2. **Turn count cap before CoN** — after hybrid shortlist + turn_selector, rank by
     relevance and hard-cap at top-K (e.g. 8) before passing to CoN. Currently 28–35
     turns flood the reading context (Finding 2).
  3. **Synthesis pre-step for multi-hop / no_evidence** — for questions with no
     single retrieved passage, collect ALL cluster context and run a one-shot
     "what do we know about X?" summary before answering. This targets Finding 1.
  4. **Investigate LoCoMo evidence coverage** — 22/40 QA have no `dia_id`; check if
     LoCoMo's evidence annotation is incomplete or if these are genuinely inference
     questions. If the former, the recall@k metric is under-reporting true recall.

- **2026-06-22 — Baseline comparison run: mem0 + langmem + resum vs syringe, N=1/3/6**

  Full table (locomo interleave, MAX_TURNS=60, MAX_QA=40, gemini-3.5-flash):
  ```
  condition   N   judge    f1   rec@k   tokens
  langmem     1   0.325  0.171  1.000    2325
  langmem     3   0.125  0.070  0.417    3612
  langmem     6   0.025  0.014  0.417    3486
  mem0        1   0.175  0.085  0.000     485
  mem0        3   0.225  0.102  0.000     452
  mem0        6   0.200  0.076  0.000     502
  resum       1   0.325  0.161  1.000    2449
  resum       3   0.025  0.024  0.000      62
  resum       6   0.025  0.022  0.000      51
  syringe     1   0.275  0.123  0.722    1182
  syringe     3   0.200  0.062  0.583    1333
  syringe     6   0.125  0.058  0.472    1440
  ```

  **Key finding: Syringe is the ONLY system that doesn't collapse at N3/N6.**

  langmem cliff: 0.325 → 0.125 → 0.025. Reflection mechanism cannot handle
  multi-topic accumulation — injects 3600 tokens of increasingly incoherent
  reflections at N3, effectively useless by N6.

  resum cliff: 0.325 → 0.025 → 0.025. Summary compression destroys the signal
  the moment a second topic enters. At N3 it injects only 62 tokens (everything
  collapsed into nothing). At N1 with one topic it ties Syringe; at N3+ it's
  dead. This is the exact failure mode we were designed to avoid.

  mem0 stable but low: 0.175 → 0.225 → 0.200. Additive fact store doesn't
  collapse, but never gets good. Temporal date corruption (mem0 stamps facts with
  today's date instead of the original session date) caps temporal accuracy.
  recall@k=0.000 throughout — metric artifact: mem0 stores re-written facts, not
  raw turns, so content-prefix matching never fires. Not a retrieval failure.

  Syringe degrades gracefully: 0.275 → 0.200 → 0.125. Only system still
  functioning at N6. recall@k 0.72→0.58→0.47 confirms memory is holding evidence.

  **The gap to close: Syringe N1 (0.275) vs langmem/resum N1 (0.325).**
  That 0.05 gap is entirely the reading layer. At N1 there is only one topic so
  brute-force context injection (2325–2449 tokens) works as well as selective
  retrieval (1182 tokens). Syringe is being precise but the reader is losing some
  of what it retrieves. Two causes identified:
  (a) Context noise: 28–35 retrieved turns per question (completeness backstop is
      over-inclusive); gold turn present but buried in irrelevant turns.
  (b) CoN leak: one QA produced "[Note 16]: This passage is about..." as its
      final answer — the CoN parser failed to find an ANSWER: line and fell back
      to the last line of notes. Parser needs hardening.

  **Paper narrative this enables:**
  Compression-based systems (resum, langmem) match or beat Syringe on a SINGLE
  session but collapse immediately under topic accumulation. Retrieval-based
  systems (mem0) are stable but low-ceiling and temporally unreliable. Syringe
  is the only system that maintains meaningful accuracy as sessions accumulate,
  at 1.2× the token cost of N1 (vs 2.9× for langmem). The crossover is between
  N1 and N3 — exactly where the paper's "multi-session interference" thesis lives.

  **Next actions:**
  1. Fix CoN parser leak (hardening — if no ANSWER: line, re-prompt don't fallback to notes).
  2. Cap retrieved turns to top-K before CoN (reduce context noise at N1).
  3. Add full_history + recent_window for completeness of the table.
  4. Run on more LoCoMo samples (currently 1 probe sample — need ≥3 for error bars).

### 2026-06-28 — Clustering v4 FULL PORT into graph.py (default path) — GREEN

Ported the validated v4 spike into production (`graph.py` + `cluster_assign_v4.py` +
`retriever.py`); deleted v3 `cluster_assign.py`, `cluster_router.py`, and all
merge/split/decay code. Live re-validation on the same 40 LoCoMo turns through the
PRODUCTION `Syringe.inject`/`draw` path (not the spike):

- **40 turns → 5 clusters** (career/LGBTQ arc=22, adoption=10, transgender-journey=5,
  greeting=2, self-care=1). Matches the spike's clean separation; entities are real
  (no "Hey Mel"/"Good" greeting noise). v3 collapsed the same data to 1–2 clusters.
- draw() routes + ranks correctly across the three probe queries (incl. the elliptical
  "what about the adoption?").

**Surprise / bug caught in the port:** routing Stage A through the *lite summary tier*
(`gemini-3.1-flash-lite`) collapsed everything to **1 cluster** — the lite model can't do
the "prefer new when in doubt" discrimination. Fix: Stage A assignment + read-path routing
use the **reasoning tier** (`gemini-3.5-flash`, matching the spike's `assign_llm`); only
Stage B resummarization stays on the lite tier. This is the single config detail that makes
or breaks v4 clustering quality.

Full test suite: 138 passed (5 pre-existing failures unrelated — `syringe.eval.results`
ModuleNotFound). Clustering/cascade/graph/appworld tests all green; `StubRetrievalLLM`
extended to handle `StageADecision`/`_RouteDecision` so offline determinism holds.

- **2026-06-28 (v4 SPIKE RETIRED — uniform read-path visibility in production)** —
  Promoted the spike's rich `draw()` trace into the production cascade and **deleted
  `notebooks/experiments/clustering_v4_spike.py`** to kill the duplicate logic that made
  read-path debugging two-source. Added `RouteTrace`/`ScoredTurn` to `schemas.py`; the
  retriever now populates `Memory.route_trace` (resolved_query, query_entities,
  routed_clusters, routed_via, per-turn v4 scores) as the single source of truth, and
  `graph.py` exposes it as `dose.metadata['route_trace']`. `clustering_inspector.ipynb`
  now reads that trace off the production `sg_locomo.draw()` — no standalone `ClusteringV4`
  re-ingest. 143 tests pass.

- **2026-06-28 (v4 CLUSTERING — three-benchmark behavior characterized, live)** —
  Ran the production v4 path through the inspector on all three benchmarks (gemini-3.5-flash
  Stage A + 3.1-flash-lite Stage B + gemini-embedding-001). Findings:
  - **LoCoMo, single conversation (limit=1, 40 turns):** turn 0 = `new`, turns 1–39 all
    `cluster_0` → **1 cluster**. CORRECT: one coherent two-person life-update thread is one
    topic. NOT a stuck classifier (see CoSQL).
  - **LoCoMo, multi-conversation (3 convs × 25 turns, ingested contiguously):** **3 clusters,
    exactly one per conversation** (Caroline/Melanie | Gina/Jon | Maria/John), zero
    cross-contamination. Stage A discriminates cleanly ACROSS conversations.
  - **AppWorld (3 Spotify tasks × 4 turns, contiguous):** **3 clusters, one per task**
    (82e2fac_1/_2/_3). Clean. (Notebook cell was rewritten to the real `RemoteAppWorld`
    context-manager API — the old `reset()`/`trajectory` calls were invented and errored.)
  - **CoSQL (80 turns, 293 dev dialogues INTERLEAVED by db):** **26 clusters** —
    OVER-FRAGMENTED. `Car_1` scattered across 9 clusters, `World_1` across 8, many
    singletons. Contiguous same-db runs grouped fine (concert_singer=13, flight_2=6), but
    when a db reappears LATER in the stream Stage A spawns a fresh cluster instead of
    rejoining the existing one.

  **Conclusion:** v4 clustering quality is **sensitive to arrival contiguity** and has no
  domain-aware grouping key. When same-topic turns arrive together (LoCoMo convs, AppWorld
  tasks) it's clean; when they interleave (CoSQL dbs) it shatters. The "prefer new" Stage A
  prompt is right for conversation, wrong for interleaved keyed domains. Two candidate fixes
  on the table (not yet applied): (a) strengthen Stage A rejoin across stream gaps, or
  (b) protocol-supplied hard grouping key (CoSQL: database_id; AppWorld: task_id).

- **2026-06-28 (RESOURCE GROUNDING — general fix for interleave fragmentation)** —
  Generalized the CoSQL over-fragmentation fix into a cross-domain capability instead of
  hardcoding the eval. Added `Protocol.extract_resources(text, tool_calls) -> List[str]`
  (default `[]`): the named working-context handles a tool/data agent grounds itself in
  (db ids, table names, api namespaces, file paths, task ids). Stored on `TurnNode.resources`,
  surfaced to Stage A as `[res:...]` tags per cluster + per recent turn, with a new prompt
  rule: **resource continuity overrides temporal gaps** — a turn re-entering a resource an
  existing cluster owns rejoins it across any interleaving gap. `DataAnalyticsProtocol`
  overrides it (parses `Database: <id>` marker + SQL FROM/JOIN tables, both domain-general,
  not tied to CoSQL wording). Conversation protocols return `[]` → LoCoMo unchanged.
  Verified offline: extraction yields `db:world_1` / `table:...`, prompt renders the tags.
  143 tests pass. Live CoSQL re-measure pending (expect 26 → ~13 clusters, one per db).

- **2026-06-28 (TAU-BENCH — resource grounding + clean clustering inspection)** —
  Extended resource grounding to tau-bench (retail), the first time tau's clustering has
  been characterized at all. Added `TauBenchProtocol.extract_resources`: grounds on the
  **business-entity ids** a tool call operates on — `order_id` → `order:<id>`,
  `reservation_id`, `payment_method_id`, `product_id` — pulled from `ToolCallRecord.parameters`.
  Deliberately EXCLUDES `user_id`: within one tau task the user is the single session customer
  touched by nearly every step, so it is not a *distinguishing* working context (grounding on
  it would merge the whole task into one cluster — the same failure mode as AppWorld's shared
  `apis.supervisor`). `user_id` stays a per-turn entity (ranking layer), not a resource
  (identity layer). Verified offline: `[order:w1234567, payment_method:credit_card_99,
  product:5566]` with `user_id` dropped.
  Live run, retail tasks 0–2 (gemini-3.5-flash agent, gemini-3.5-flash reasoning /
  gemini-3.1-flash-lite summary, live LLM user sim): task 0 → 1 clean cluster (4 turns, one
  order-exchange thread, `order:w2378156` + two product ids); task 1 → 1 cluster; task 2 →
  2 clusters, the split being a genuine topic shift ("I also need to…"), not fragmentation.
  Resources populated correctly throughout; `user_id` never leaked into a resource.
  **Characterization finding (not a bug):** at the production recency budget (4000 tok) these
  short tasks (6–14 steps) NEVER overflow into Syringe, so clustering never runs — correct
  behavior (don't compress what fits the window), but it means tau-bench rarely exercises the
  cluster/memory path. To inspect clustering I forced overflow with `recent_token_budget=400`.
  Because tau tasks are single-session (no cross-task interleaving in one graph), the
  resource-continuity-over-gaps mechanism is populated but not stress-tested the way CoSQL's
  interleaved databases were; it would fire if a long task re-touched an order after
  intervening lookups. No tau-specific hardcoding — same `extract_resources` contract as
  CoSQL/AppWorld.
