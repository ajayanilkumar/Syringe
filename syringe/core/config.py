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
    # Both backstops fired ZERO times across 3,349 recorded draws -- the router
    # and selector never returned empty in practice. Kept at 0 so a dead path
    # cannot silently widen the dose; >0 restores (ablation).
    turn_selector_fallback_k: int = 0  # selector returned [] -> inject top-k similar turns
    cluster_router_fallback_k: int = 2  # router returned [] -> embedding-nearest k clusters
                                        # (kept: this is the ONLY path that saves a draw
                                        #  from injecting nothing at all)
    # Marks the embedding-nearest N clusters in the router prompt as
    # "[~similar to the query]". Previously declared but NEVER READ -- its stated
    # intent was to force-union those clusters into the route, which is the
    # recall-widening pattern this design removed. It is now a HINT the router
    # weighs; nothing is added to the route without the LLM choosing it. 0 = off.
    router_top_n_clusters: int = 2
    adjacency_expand_k: int = 0         # OFF: turn ids are GLOBAL order, so under
                                        # interleaving the 'neighbours' are other
                                        # conversations. >0 restores (ablation).
    _adjacency_expand_k_doc: str = ""   # (see retriever.py for the measurement)
    # legacy comment: pull +-k temporal neighbors of each selected turn (free conversation/tool locality)
    query_enrich_recent_k: int = 2      # enrich the RETRIEVAL EMBEDDING with the last-k turns (anaphora/thread anchoring; LLM prompts keep the clean query)
    # Inter-cluster reference links (Win 1b/1c): bridge clusters so retrieval reaches
    # related evidence regardless of cluster scatter.
    use_reference_links: bool = True
    reference_link_m: int = 3           # link each new turn to its top-M similar prior turns
    reference_link_threshold: float = 0.5   # only link above this cosine similarity
    link_traversal_hops: int = 0        # OFF: entity-overlap forces links past
                                        # threshold, so the reference graph is
                                        # near-complete. >0 restores (ablation).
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

    # Topical anchors from the routed cluster(s) attached to every RouteTrace
    # (see RouteTrace.cluster_entities). Grounds a resolved query in its thread's
    # standing subject, which resolution alone omits because it is not in the
    # question. 0 disables (ablation arm). Four measured as well as twelve on
    # CORAL, so the default is deliberately small.
    cluster_entity_budget: int = 4

    # --- Context narrator (final dose composition) ---------------------------------
    # One structured LLM call sees every retrieved turn and artifact at once and
    # writes the dose against a token contract. Replaces three mechanisms that
    # each saw only part of the picture: the artifact fragmenter (judged each
    # artifact in isolation, so it shipped byte-identical duplicates "for recall
    # redundancy"), the completeness check (add-only, self-disabled above 15% of
    # budget), and budget_allocation's fixed per-section split.
    #
    # Artifacts are never rewritten -- the narrator names them and they render
    # verbatim from the store.
    use_narrator: bool = True            # the dose is composed, not concatenated;
                                         # False restores greedy assembly (ablation)
    narrator_budget: int = 0             # 0 = use context_budget
    narrator_max_tokens: int = 1200      # generation cap for the call itself
    narrator_retries: int = 2            # malformed/failed output is retried
    # Strict mode raises NarratorError instead of falling back to the
    # deterministic path. Either way the outcome is recorded in cascade_trace --
    # a draw that silently concatenated while claiming to be narrated is the
    # failure worth preventing.
    narrator_strict: bool = False
    # Last-k turns appended ON TOP of the narrated dose, verbatim. Conversational
    # continuity, not retrieved evidence: the narrator never sees or rewrites them.
    narrator_recent_k: int = 3

    # --- Selection strictness (Tier 2) --------------------------------------------
    # After the selector answers, keep only turns scoring >= turn_select_min_score
    # and cap at turn_select_top_k. Thresholding is only meaningful because the
    # score is now a bounded blend comparable across turns and draws.
    # A query depends on one or two turns in practice; the selector is told to be
    # strict but it is also the ONLY stage that judges relevance, so the cap is
    # enforced rather than trusted. 0 disables the gate (ablation arm).
    turn_select_top_k: int = 3
    turn_select_min_score: float = 0.0     # absolute floor in [0,1]; 0 = cap only

    # Keywords pooled from every member turn's entities+keyphrases and shown to
    # the router beside the summary. A summary states a thread's dominant topic,
    # so it cannot represent a 13-turn cluster's minority content; keywords carry
    # that vocabulary without restoring the key_data inventory. 0 disables.
    cluster_keywords_n: int = 10

    # --- Routing strictness (Tier 1) ----------------------------------------------
    # Hard cap on clusters opened per draw, enforced in code after the LLM answers.
    # Every downstream stage draws candidates from the routed clusters, so an extra
    # cluster is not a cheap hedge: an observed camping question opened FOUR
    # clusters and shipped ~80 turns. 1 = strictest.
    route_max_clusters: int = 2

    # --- Turn scoring (Tier 2) ----------------------------------------------------
    # score = w·cos(query,turn) + (1-w)·lexical_overlap, both in [0,1], weights
    # summing to 1 — so the score is comparable across turns and draws and can
    # therefore carry a THRESHOLD. Lexical side = entities ∪ keyphrases, both
    # already extracted at ingest.
    score_embedding_weight: float = 0.8
    score_legacy: bool = False        # ablation: previous length-damped formula

    # --- Cluster summaries (Tier 1 routing signal) -------------------------------
    # A cluster summary is read by the router on EVERY draw, once per cluster, so
    # its length is a recurring prompt cost and its content decides routing.
    #
    #   "topical" (default) — topic + state + <=8 entities. What the thread is
    #       ABOUT. This is a routing signal.
    #   "detailed" — the previous rendering, including the key_data dump of every
    #       value the thread produced. Kept only so the ablation arm reproduces.
    #
    # Observed with "detailed": a cluster summary inlined 15+ result values, and a
    # question about camping opened FOUR clusters because several summaries merely
    # mentioned overlapping terms. Routing is topical; evidence comes from turns.
    # A turn summary's only consumer is the cluster summariser (the turn's own
    # text reaches the agent verbatim), so it needs to say what the turn was
    # ABOUT and nothing more. Must stay well below cluster_summary_max_tokens —
    # a cluster summary is built from many of these.
    turn_summary_max_tokens: int = 40

    cluster_summary_style: str = "topical"       # "topical" | "detailed"
    cluster_summary_max_tokens: int = 150        # hard ceiling, enforced post-hoc

    # --- Budget arbitration -----------------------------------------------------
    # How the dose is cut down when retrieved evidence exceeds context_budget.
    #
    #   "greedy" (default) — deterministic: keep items in cascade relevance order
    #       until the budget is spent, drop the tail. Free, reproducible, and
    #       correct whenever the ranking is correct.
    #   "llm" — ask the reasoning tier which candidates actually bear on the
    #       query, then greedy-fill in that order. Costs one extra call per
    #       CONTENDED draw and falls back to greedy on any failure.
    #
    # Why the option exists: greedy trims the *tail of a ranking*, so a turn the
    # v4 scorer under-ranks is dropped even when it is the only turn that answers
    # the question — a silent recall loss that looks identical to a retrieval
    # miss from outside. The LLM arbiter judges bearing-on-the-query rather than
    # similarity, which is a different and usually better criterion at the margin.
    #
    # IMPORTANT SCOPE: arbitration runs on the ALREADY-RETRIEVED candidate set.
    # It cannot recover evidence the cascade never selected. It addresses
    # eviction, not retrieval misses.
    budget_selector: str = "greedy"          # "greedy" | "llm"
    # Skip the arbiter when everything already fits: an uncontended draw needs no
    # decision, so the cost is paid only where the budget actually binds.
    budget_llm_only_when_contended: bool = True

    # --- Dose fidelity (Tier 2) -------------------------------------------------
    # How a retrieved turn is rendered into the dose as *evidence*.
    #
    # verbatim_turn_evidence=True renders the turn's ORIGINAL text
    # (``user_query``) and falls back to the Stage-A paraphrase
    # (``resolved_text``) only when the original is missing. False restores the
    # earlier behaviour, which preferred the paraphrase.
    #
    # The paraphrase is self-contained, which is why it was preferred — but it is
    # LLM-generated prose, and prose loses the specifics an answer is graded on.
    # Measured on LoCoMo (interleave, N=6): Syringe declined to answer 49% of
    # ANSWERABLE questions, and on 38% of those declines the gold evidence was
    # verifiably present in the dose — it had simply been paraphrased out
    # ("...her support network has been amazing" retained, "for 4 years"
    # dropped). Baselines that keep extracted facts verbatim declined 3-8%.
    #
    # This is the summarisation-loss failure mode the framework exists to avoid,
    # reappearing inside Tier 2 on conversational data where Tier 3 (artifacts,
    # always verbatim) is dormant. Keeping evidence verbatim makes Tier 2 behave
    # like Tier 3.
    verbatim_turn_evidence: bool = True
    # Characters of the agent/partner response kept per rendered turn. In dialogue
    # the answer is as often in the reply as in the query, and the previous 200
    # truncated mid-sentence. Budget trimming still governs how many turns fit;
    # this governs how much of each survives.
    turn_response_chars: int = 400
    # Fact-boosted candidates get their OWN top-M budget, independent of
    # reference_link_m, so they don't have to out-rank strong turn-level matches
    # for the same fixed slots (F11: adding fact-level comparisons multiplies the
    # number of above-threshold candidates, which starved the turn-level cap).
    fact_link_m: int = 3
    retrieval_max_tokens: int = 1024   # max output tokens per cascade LLM decision
    enable_fragmenting: bool = True    # Layer 3 fragment extraction (else whole-artifact)
    fragment_max_tokens: int = 600     # cap per rendered artifact fragment
    llm_cluster_assignment: bool = True  # write-path: v4 Stage A LLM assignment (else cosine fallback)
    # OFF: an add-only recall pass that self-skips once the dose exceeds 15% of
    # budget -- so on exactly the bloated doses where a miss matters, the stage
    # that could catch it turns itself off. It ran on ~7% of CoSQL draws and
    # skipped 811 of 1,636. The narrator now owns final dose composition.
    completeness_check: bool = False     # final recall-safety pass: back-fill missing turns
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
