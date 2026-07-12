"""Configuration for Syringe (renamed from SessionGraphConfig)."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Dict


def apply_env_ablation(cfg: "SyringeConfig") -> "SyringeConfig":
    """Apply SYRINGE_ABLATION (a JSON dict of config overrides) to ``cfg``.

    The T5 ablation harness runs the SAME eval scripts with one flag flipped,
    e.g. SYRINGE_ABLATION='{"enforce_budget": false}'. Unknown keys are
    rejected loudly (a typo silently running the FULL system would corrupt an
    ablation row). Returns cfg for chaining; no-op when the env var is unset."""
    raw = os.getenv("SYRINGE_ABLATION")
    if not raw:
        return cfg
    overrides = json.loads(raw)
    for k, v in overrides.items():
        if not hasattr(cfg, k):
            raise ValueError(f"SYRINGE_ABLATION: unknown config field {k!r}")
        setattr(cfg, k, v)
    print(f"[ablation] config overrides applied: {overrides}")
    return cfg


@dataclass
class SyringeConfig:
    # Context budget
    context_budget: int = 8000

    # Clustering (v4: LLM-reasoned self-contained clusters; no merge/split/decay)
    cluster_threshold: float = 0.65        # cosine fallback only (use_clustering ablation)
    max_clusters: int = 20

    # --- Clustering v4 knobs (write: Stage A assign+resolve+NER, Stage B resummary) ---
    k_prev_turns: int = 6                  # previous-k turns shown to Stage A / routing
    resummary_full_interval: int = 8       # full cluster re-read every N turns (drift fight)
    resummary_full_boundaries: tuple = (15, 30, 50)  # also full re-read at these sizes
    cluster_scaling_prefilter: bool = False  # optional centroid pre-filter (OFF; kept for ablation)
    # v4 read: within-cluster turn ranking
    draw_topk_turns: int = 5               # top-k length-normalized turn sims averaged per cluster
    ner_overlap_weight: float = 0.25       # NER-overlap bonus added to turn score
    length_norm_cap: int = 40              # token cap for sqrt length-normalization
    route_fallback_k: int = 2              # embedding-nearest clusters if router returns []

    # Reference detection
    reference_similarity_threshold: float = 0.70
    max_references: int = 10

    # Maintenance (v4: merge/split/decay removed; clusters are self-contained)
    maintenance_interval: int = 5  # retained for back-compat; no maintenance pass runs

    # Budget allocation (should sum to <= 0.90, leaving headroom for overhead)
    budget_allocation: Dict[str, float] = field(default_factory=lambda: {
        "cluster_summaries": 0.15,
        "recent_context": 0.15,
        "referenced_turns": 0.35,
        "referenced_artifacts": 0.25,
    })

    # Models (interpreted by the chosen provider)
    embedding_model: str = "gemini-embedding-001"
    # Default LLM provider for the factory (syringe.llm.make_summary_llm /
    # make_reasoning_llm). "openai" | "gemini". Overridable via SYRINGE_LLM_PROVIDER.
    llm_provider: str = "openai"
    # Two-tier LLM routing (v3): a LIGHT model handles summaries + cheap "which
    # bucket / is-it-present" decisions (recency gate, cluster routing &
    # assignment); a REASONING model handles "what exactly to pick and why"
    # (turn selection, artifact fragmenting). These names feed the provider
    # factory; the resulting model objects are passed to
    # Syringe(summary_llm=, reasoning_llm=).
    summary_model: str = "gpt-5.4-nano"      # light  (OpenAI default)
    reasoning_model: str = "gpt-5.4-mini"    # reasoning (OpenAI default)

    # Artifact storage
    max_artifact_size_bytes: int = 50_000_000
    compact_repr_max_tokens: int = 200

    # Behaviour toggles
    generate_summaries: bool = True   # if False, use cheap extractive summaries
    recent_turn_count: int = 2

    # --- v3 smart-retrieval cascade (spec §6.3-NEW) ---
    always_include_recent_k: int = 4   # last-k turns always seeded into every draw (replaces the recency gate)
    cluster_shortlist_cap: int = 8     # <= cap: show LLM all clusters; else embed-shortlist top-N
    turn_shortlist_cap: int = 12       # same, for turns within a cluster (safety cap on the hybrid shortlist)
    hybrid_semantic_weight: float = 0.65  # within-cluster shortlist: blend 65% semantic cosine + 35% BM25 lexical
    hybrid_keep_threshold: float = 0.15   # keep candidates with blended score >= this (recall-tuned, not top-k)
    turn_selector_fallback_k: int = 3  # if selector returns [] in a relevant cluster, inject top-k similar turns (recall backstop)
    cluster_router_fallback_k: int = 2  # if router returns [] (rejects all clusters), fall back to embedding-nearest k clusters (recall backstop)
    router_top_n_clusters: int = 2      # always union the embedding-nearest N clusters into the route (thread-scatter backstop)
    adjacency_expand_k: int = 1         # pull +-k temporal neighbors of each selected turn (free conversation/tool locality)
    query_enrich_recent_k: int = 2      # enrich the RETRIEVAL EMBEDDING with the last-k turns (anaphora/thread anchoring; LLM prompts keep the clean query)
    # Inter-cluster reference links (Win 1b/1c): bridge clusters so retrieval reaches
    # related evidence regardless of cluster scatter.
    use_reference_links: bool = True
    reference_link_m: int = 3           # link each new turn to its top-M similar prior turns
    reference_link_threshold: float = 0.5   # only link above this cosine similarity
    link_traversal_hops: int = 1        # at retrieval, expand selected turns along this many link hops
    # Per-turn metadata (Win 3): cheap extractive entities/keyphrases + multi-vector key
    extract_metadata: bool = True       # extract entities/keyphrases + enriched-key embedding at ingest (no LLM)
    extract_facts_llm: bool = False     # OPTIONAL: also extract atomic facts via LLM (extra per-turn call)
    # Cap on facts extracted per turn (extract_facts_llm). NOTE: keep this generous.
    # A buried cross-reference is by nature the LEAST-salient, trailing claim in a turn,
    # so the fact extractor emits it LAST; a tight cap (was 4) systematically truncated
    # exactly the connecting fact the fact-links exist to catch (F17). 8 leaves headroom
    # for a turn's dominant-topic facts plus the trailing dependency clause.
    max_facts_per_turn: int = 8
    # Sub-turn fact-level reference links: extends _wire_reference_links with a
    # fact<->fact similarity boost (same mechanism as the entity-overlap boost,
    # same reference_link_threshold/reference_link_m) so a buried, weakly-worded
    # claim can bridge clusters even when the whole-turn embeddings don't.
    # Requires extract_facts_llm=True to have any facts to compare.
    use_fact_links: bool = False
    # Fact-boosted candidates get their OWN top-M budget, independent of
    # reference_link_m, so they don't have to out-rank strong turn-level matches
    # for the same fixed slots (F11: adding fact-level comparisons multiplies the
    # number of above-threshold candidates, which starved the turn-level cap).
    fact_link_m: int = 3
    retrieval_max_tokens: int = 1024   # max output tokens per cascade LLM decision
    enable_fragmenting: bool = True    # Layer 3 fragment extraction (else whole-artifact)
    fragment_max_tokens: int = 600     # cap per rendered artifact fragment
    llm_cluster_assignment: bool = True  # write-path: v4 Stage A LLM assignment (else cosine fallback)
    completeness_check: bool = True      # final recall-safety pass: back-fill missing turns
    # Completeness only fires when the assembled memory is SMALL relative to the
    # budget (the cascade genuinely found little). When the dose is already
    # well-filled, a second recall pass just back-fills noise — the observed
    # "28-35 turns injected, gold turn buried" failure mode. 1.0 = always run
    # (legacy behavior); 0 disables via the master switch instead.
    completeness_trigger_ratio: float = 0.5

    # Budget enforcement (the precision mechanism): the dose is filled with
    # memory items in cascade relevance order until context_budget is spent;
    # the rest are trimmed. Deterministic — no LLM call. The recent-k window is
    # exempt (it anchors the live thread; its size is caller-controlled via
    # always_include_recent_k). Ablation "w/o budget" sets this False.
    enforce_budget: bool = True
    budget_min_keep: int = 1             # never trim below this many non-recent items

    # Phase-2 precision rerank — ABLATION ARM. The default precision mechanism
    # is the deterministic budget trim above (enforce_budget); this optional LLM
    # pass exists to compare "LLM-scored trim" against it. When on, adds one
    # reasoning_llm call per draw.
    rerank: bool = False                  # enable the Phase-2 precision reranker
    rerank_min_score: float = 0.3         # keep candidates scoring >= this (0-1)
    rerank_exempt_recent: bool = True     # recent-k turns bypass the rerank trim
    rerank_min_keep: int = 1              # never trim below this many turns (safety floor)

    # Ablation toggles (all True = full system). Used for the ablation study.
    use_clustering: bool = True          # Tier 1: topical clustering
    use_artifacts: bool = True           # Tier 3: raw artifact storage/retrieval
    use_reference_detection: bool = True  # multi-signal reference detection
    use_entity_overlap: bool = True      # entity-overlap signal within detection
    use_semantic_refs: bool = True       # semantic-similarity signal within detection
    use_budget_allocation: bool = True   # tiered budget vs. uniform split
    use_lineage: bool = True             # artifact derived-from tracking
