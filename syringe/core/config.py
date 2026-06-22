"""Configuration for Syringe (renamed from SessionGraphConfig)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict


@dataclass
class SyringeConfig:
    # Context budget
    context_budget: int = 8000

    # Clustering
    cluster_threshold: float = 0.65
    cluster_merge_threshold: float = 0.85
    max_clusters: int = 20

    # Reference detection
    reference_similarity_threshold: float = 0.70
    max_references: int = 10

    # Maintenance
    maintenance_interval: int = 5
    decay_rate: float = 0.01

    # Budget allocation (should sum to <= 0.90, leaving headroom for overhead)
    budget_allocation: Dict[str, float] = field(default_factory=lambda: {
        "cluster_summaries": 0.15,
        "recent_context": 0.15,
        "referenced_turns": 0.35,
        "referenced_artifacts": 0.25,
    })

    # Models (interpreted by the chosen provider)
    embedding_model: str = "gemini-embedding-001"
    # Two-tier LLM routing (v3): a LIGHT model handles summaries + cheap "which
    # bucket / is-it-present" decisions (recency gate, cluster routing &
    # assignment); a REASONING model handles "what exactly to pick and why"
    # (turn selection, artifact fragmenting). Names are documentation; the actual
    # model objects are passed to Syringe(summary_llm=, reasoning_llm=).
    summary_model: str = "gemini-3.1-flash-lite"     # light
    reasoning_model: str = "gemini-3.5-flash"        # reasoning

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
    retrieval_max_tokens: int = 1024   # max output tokens per cascade LLM decision
    enable_fragmenting: bool = True    # Layer 3 fragment extraction (else whole-artifact)
    fragment_max_tokens: int = 600     # cap per rendered artifact fragment
    llm_cluster_assignment: bool = True  # write-path: LLM decides cluster join (else cosine)
    cluster_assign_ceiling: float = 0.85  # above this → join nearest, skip LLM (clearly same topic)
    cluster_assign_floor: float = 0.45   # below this → force new cluster, skip LLM (clearly different)
    completeness_check: bool = True      # final recall-safety pass: back-fill missing turns

    # Re-clustering split (fires inside _maintain_clusters when a cluster grows too large)
    split_turn_limit: int = 30          # cluster with >= this many turns triggers a split attempt
    split_max_subgroups: int = 3        # P1 proposes at most this many sub-groups (2 or 3)
    enable_cluster_split: bool = True   # ablation toggle: disable split entirely

    # Ablation toggles (all True = full system). Used for the ablation study.
    use_clustering: bool = True          # Tier 1: topical clustering
    use_artifacts: bool = True           # Tier 3: raw artifact storage/retrieval
    use_reference_detection: bool = True  # multi-signal reference detection
    use_entity_overlap: bool = True      # entity-overlap signal within detection
    use_semantic_refs: bool = True       # semantic-similarity signal within detection
    use_budget_allocation: bool = True   # tiered budget vs. uniform split
    use_lineage: bool = True             # artifact derived-from tracking
