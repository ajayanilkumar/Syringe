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

    # Maintenance (v4: merge/split/decay removed; clusters are self-contained)
    maintenance_interval: int = 5  # retained for back-compat; no maintenance pass runs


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
    # DEAD as of v4 -- nothing reads this. v4 routes over ALL cluster summaries
    # (_render_clusters truncates nothing); the v3 centroid shortlist it used to
    # cap was removed because the cosine hint misfired -- on "What is Caroline's
    # identity?" it marked the greeting/career threads as nearest and left the
    # LGBTQ thread unmarked, whose keywords literally contain "transgender".
    # Kept only so existing configs/ablations that set it do not break.
    # The real scaling limit is now PROMPT SIZE: every cluster summary is re-read
    # on every draw, so n_clusters x cluster_summary_max_tokens is a per-draw cost.
    cluster_shortlist_cap: int = 8     # (unused)
    # The within-cluster shortlist is a THRESHOLD, not a top-k: every turn
    # scoring >= hybrid_keep_threshold reaches the selector, with its date. The
    # cap is an escape hatch only (0 = no cap) -- a cap would put an
    # embedding+BM25 score in charge of what the LLM is allowed to see.
    turn_shortlist_cap: int = 0
    hybrid_semantic_weight: float = 0.65  # within-cluster shortlist: blend 65% semantic cosine + 35% BM25 lexical
    hybrid_keep_threshold: float = 0.3    # absolute floor on 0.65*cosine + 0.35*minmax(bm25)
    # Both backstops fired ZERO times across 3,349 recorded draws -- the router
    # and selector never returned empty in practice. Kept at 0 so a dead path
    # cannot silently widen the dose; >0 restores (ablation).
    # ABLATION ARM. False = skip scored LLM selection within the routed
    # clusters and fall back to plain recency, reducing the read path to a
    # recent-history baseline while leaving router/narrator intact.
    use_turn_selector: bool = True
    turn_selector_fallback_k: int = 0
    adjacency_expand_k: int = 0         # OFF: turn ids are GLOBAL order, so under
                                        # interleaving the 'neighbours' are other
                                        # conversations. >0 restores (ablation).
    _adjacency_expand_k_doc: str = ""   # (see retriever.py for the measurement)
    # legacy comment: pull +-k temporal neighbors of each selected turn (free conversation/tool locality)
    # Multi-query retrieval: paraphrase the resolved query N ways, embed each,
    # and max-pool the shortlist scores so a turn only has to match ONE
    # phrasing. Aimed at the SELECTOR-stage losses measured on LoCoMo N=1 --
    # 29 of 62 non-adversarial failures had gold in the routed cluster but not
    # in the selector's view; multi_hop was worst (12 of 18), the expected shape
    # since a multi-hop question phrases the link differently from either turn.
    # Costs one summary-tier call + N embeddings per draw.
    # Below this many turns in memory, the narrator KEEPS recent turns rather
    # than judging each on merit. Short sessions (tau2 median 5 turns, 94%
    # single-cluster) have no long-range structure to retrieve, and a plain
    # recent-history baseline beats retrieval there (0.254 vs 0.184) precisely
    # because it does not discard context to save budget.
    short_memory_turns: int = 12
    multi_query: bool = True
    multi_query_variants: int = 3
    query_enrich_recent_k: int = 2      # enrich the RETRIEVAL EMBEDDING with the last-k turns (anaphora/thread anchoring; LLM prompts keep the clean query)
    # Inter-cluster reference links (Win 1b/1c -> Win 1d, two-stage): bridge clusters
    # so retrieval reaches related evidence regardless of cluster scatter, WITHOUT
    # the old mechanism's failure mode (entity-overlap force-promoted ANY
    # shared-entity pair past threshold, so the graph went near-complete whenever
    # one name recurred). See graph.py::_wire_reference_link for the two-stage
    # replacement: Stage 1 finds the single best CROSS-CLUSTER candidate above
    # this threshold (cheap, no LLM); Stage 2 verifies it with one LLM call, only
    # if Stage 1 found something. At most one outgoing link per turn.
    use_reference_links: bool = True
    reference_similarity_threshold: float = 0.70  # Stage 1 gate; repurposed from
                                                    # the old dead field of the same name
    # Per-turn metadata (Win 3): cheap extractive entities/keyphrases + multi-vector key
    extract_metadata: bool = True       # extract entities/keyphrases + enriched-key embedding at ingest (no LLM)
    extract_facts_llm: bool = True      # atomic facts via LLM (one extra call per turn)
    # Cap on facts extracted per turn (extract_facts_llm). NOTE: keep this generous.
    # A buried cross-reference is by nature the LEAST-salient, trailing claim in a turn,
    # so the fact extractor emits it LAST; a tight cap (was 4) systematically truncated
    # exactly the connecting fact the fact-links exist to catch (F17). 8 leaves headroom
    # for a turn's dominant-topic facts plus the trailing dependency clause.
    max_facts_per_turn: int = 8
    # Sub-turn fact-level reference links: Stage 1 (_reference_candidates) scores
    # a candidate as max(turn_embedding_sim, best_fact_sim) when both turns have
    # facts, so a buried, weakly-worded claim can still clear
    # reference_similarity_threshold even when the whole-turn embeddings don't --
    # but clearing the bar only earns a Stage-2 LLM judgment, never an automatic
    # link. Requires extract_facts_llm=True to have any facts to compare.
    use_fact_links: bool = True
    # Iteration-2 reference expansion (draw time): after iteration-1 turn
    # selection, each selected turn's (at most one) cross-cluster reference is
    # collected as a candidate and put through a SECOND, dedicated turn-selector
    # call that judges each candidate on its own merits -- never an unjudged BFS
    # admit like the old link_traversal_hops mechanism it replaces. False
    # restores iteration-1-only behaviour (ablation arm).
    reference_expand: bool = True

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
    # The narrator's summary states the ANSWER the retrieved evidence supports,
    # not just an orientation. It is the last stage and has seen every piece of
    # evidence, so it is best placed to say what that evidence means. Set False
    # for the ablation arm -- and say which arm produced a reported number, since
    # a dose containing a stated answer is a different treatment from one
    # containing only evidence.
    narrator_answers: bool = True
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

    turn_select_top_k: int = 0

    # Keywords pooled from every member turn's entities+keyphrases and shown to
    # the router beside the summary. A summary states a thread's dominant topic,
    # so it cannot represent a 13-turn cluster's minority content; keywords carry
    # that vocabulary without restoring the key_data inventory. 0 disables.
    cluster_keywords_n: int = 25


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
    # Raised 150 -> ~500 WORDS. At 150 tokens a large cluster's summary is
    # forced to be abstract ("LGBTQ+ support, self-care, and adoption
    # planning"), which is what the ROUTER reads -- so a pottery question
    # routed away from the cluster that actually held the pottery turns. A
    # wider budget lets the summary name the sub-topics it actually contains.
    #
    # Expressed in tokens because that is what the truncator counts; 500 words
    # is ~665 tokens at the usual ~1.33 tokens/word for English prose.
    cluster_summary_max_tokens: int = 665        # hard ceiling, enforced post-hoc

    # Max turns in one cluster before Stage A must start a new one.
    #
    # Stage A is pure LLM judgement -- cluster_threshold above is NOT consulted
    # on this path -- and it has no notion of size. Measured on LoCoMo N=1: 419
    # turns produced THREE clusters (last created at turn 272), one holding 286
    # turns. That mega-cluster is a strange attractor: each resummarization
    # widens its summary to cover whatever just arrived, which makes it match
    # the next turn too. Downstream that caused 37 routing + 29 selector
    # failures out of 100 scored QA.
    #
    # 0 disables the cap (previous behaviour).
    #
    # Set to 70: at LoCoMo N=1 (419 turns) that implies >=6 clusters instead of
    # 3, while keeping the cluster COUNT low enough that the router's prompt
    # stays affordable -- it re-reads every cluster summary on every draw, so
    # n_clusters x cluster_summary_max_tokens is paid per draw. A tighter cap
    # (30) would give ~14 clusters at N=1 and ~93 at N=6; at 665 tokens each
    # that is a ~62k-token router prompt on every one of 199 draws.
    max_turns_per_cluster: int = 70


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
    retrieval_max_tokens: int = 1024   # max output tokens per cascade LLM decision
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


    # Ablation toggles (all True = full system). Used for the ablation study.
    use_clustering: bool = True          # Tier 1: topical clustering
    use_artifacts: bool = True           # Tier 3: raw artifact storage/retrieval
    use_lineage: bool = True             # artifact derived-from tracking
