"""Tests for the v3 smart-retrieval cascade (spec §6.3-NEW).

Uses StubRetrievalLLM so cascade logic is exercised deterministically offline.
"""
import pandas as pd
import pytest

from syringe import Syringe, SyringeConfig, DataAnalyticsProtocol, ToolCallRecord
from syringe.embeddings import HashingEmbeddingModel
from syringe.llm import StubRetrievalLLM
from syringe.schemas import Memory, RecencyDecision
from syringe.llm.base import parse_json_into
from syringe.operations.retrieval.shortlist import shortlist


# --- schema / parsing ---

def test_parse_json_into_schema():
    d = parse_json_into('{"needs_memory": true, "sufficient_in_recent": false, '
                        '"recent_turn_ids": [1], "reasoning": "x"}', RecencyDecision)
    assert d.needs_memory and d.recent_turn_ids == [1]


def test_parse_json_graceful_on_garbage():
    d = parse_json_into("not json", RecencyDecision)
    assert d.needs_memory is False  # safe default -> no memory


# --- shortlist ---

def test_shortlist_returns_all_when_few():
    assert shortlist(["a", "b", "c"], cap=8) == ["a", "b", "c"]


def test_hybrid_shortlist_bm25_rescues_exact_terms():
    """The within-cluster shortlist blends semantic + BM25. BM25 must rescue a
    candidate containing an exact rare term (proper noun) that embeddings smear."""
    from syringe.operations.retrieval.shortlist import hybrid_shortlist
    docs = ["I love painting landscapes",
            "my guitar is a Yamaha FG800 acoustic",
            "we went hiking last weekend"]
    cands = list(range(3))
    # lexical-only blend, over cap -> the exact-match doc (idx 1) must be kept
    keep = hybrid_shortlist(cands, cap=1, query="Yamaha FG800 guitar",
                            query_embedding=None, candidate_embeddings=[None] * 3,
                            candidate_texts=docs, semantic_weight=0.0,
                            keep_threshold=0.0)
    assert keep == [1]


def test_hybrid_shortlist_is_a_threshold_not_a_topk():
    """The shortlist filters by score and never truncates: every candidate that
    clears the threshold reaches the selector, however many that is. A cap would
    put an embedding+BM25 score in charge of what the LLM is allowed to see."""
    import numpy as np
    from syringe.operations.retrieval.shortlist import hybrid_shortlist

    q = np.array([1.0, 0.0])
    near = [np.array([1.0, 0.0])] * 30          # cosine 1.0 -> passes
    far = [np.array([-1.0, 0.0])]               # cosine -1.0 -> fails
    keep = hybrid_shortlist(list(range(31)), query="", query_embedding=q,
                            candidate_embeddings=near + far,
                            candidate_texts=[""] * 31, keep_threshold=0.3)
    assert keep == list(range(30)), "all 30 passing candidates must survive"


def test_hybrid_shortlist_does_not_filter_without_signal():
    """No query embedding and no query text -> nothing to judge on, so nothing
    is dropped. Filtering on absent signal would be arbitrary."""
    from syringe.operations.retrieval.shortlist import hybrid_shortlist
    cands = ["a", "b"]
    keep = hybrid_shortlist(cands, query="", query_embedding=None,
                            candidate_embeddings=[None, None],
                            candidate_texts=["a", "b"])
    assert keep == ["a", "b"]


def test_shortlist_caps_when_many_no_embeddings():
    out = shortlist(list(range(20)), cap=5)
    assert len(out) == 5 and out == [15, 16, 17, 18, 19]  # most recent


# --- cascade behaviour ---

@pytest.fixture
def sg():
    s = Syringe(DataAnalyticsProtocol(), HashingEmbeddingModel(dim=256),
                SyringeConfig(generate_summaries=False, cluster_threshold=0.3),
                retrieval_llm=StubRetrievalLLM())
    df = pd.DataFrame({"region": ["W", "E"], "revenue": [10, 20]})
    s.inject("Load sales revenue by region",
             [ToolCallRecord("sql_executor", {"query": "SELECT * FROM sales"}, "")],
             "loaded", [df])
    s.inject("Show revenue grouped by region",
             [ToolCallRecord("pandas_transform", {"operation": "groupby"}, "")],
             "done", [df])
    return s


def test_back_reference_query_injects_memory(sg):
    dose = sg.draw("compare that revenue from earlier")
    assert dose.metadata["used_memory"] is True
    assert dose.referenced_turn_ids  # selected some turns
    assert "cascade_trace" in dose.metadata


def test_self_contained_query_gets_recent_window_not_nothing():
    """The recency GATE was removed (it guessed wrong and caused recall holes). New
    contract: every draw seeds the last-k recent turns verbatim — even a 'self-
    contained' query gets the cheap recent window rather than nothing. This trades a
    little token cost for never silently withholding context."""
    s = Syringe(DataAnalyticsProtocol(), HashingEmbeddingModel(dim=256),
                SyringeConfig(generate_summaries=False, always_include_recent_k=4),
                retrieval_llm=StubRetrievalLLM(needs_memory_default=False))
    df = pd.DataFrame({"a": [1]})
    s.inject("load data", [ToolCallRecord("sql_executor", {"query": "SELECT 1"}, "")],
             "ok", [df])
    dose = s.draw("what is the capital of France")
    # last-k recent turns are seeded -> memory is used (no gate to suppress it)
    assert dose.metadata["used_memory"] is True
    assert dose.to_string() != ""


def test_recent_k_controls_the_recent_window_size():
    """always_include_recent_k controls how many recent turns are seeded verbatim.
    With several turns and k=2, exactly the last 2 turn ids appear as the recent
    window (retrieval backstops may add OLDER turns on top, but the window itself is
    bounded by k)."""
    s = Syringe(DataAnalyticsProtocol(), HashingEmbeddingModel(dim=256),
                SyringeConfig(generate_summaries=False, always_include_recent_k=2),
                retrieval_llm=StubRetrievalLLM(needs_memory_default=False))
    for i in range(5):
        s.inject(user_query=f"turn {i}", agent_response="")
    dose = s.draw("anything")
    # the two most recent turn ids (3,4) are present in what was injected
    refs = set(dose.referenced_turn_ids)
    assert {3, 4} <= refs, f"recent window k=2 should include turns 3,4; got {refs}"


def test_first_turn_draw_is_empty():
    s = Syringe(DataAnalyticsProtocol(), HashingEmbeddingModel(dim=256),
                SyringeConfig(), retrieval_llm=StubRetrievalLLM())
    dose = s.draw("anything")
    assert dose.to_string() == ""


def test_memory_carries_reasoning(sg):
    dose = sg.draw("compare that revenue from earlier")
    mem: Memory = dose.metadata["memory"]
    assert mem.used_memory
    assert all(isinstance(it.reasoning, str) for it in mem.items)


# --- fragmenter / protocol.fragment ---

def test_dataframe_fragment_columns():
    p = DataAnalyticsProtocol()
    from syringe.core.types import ArtifactNode, ArtifactType
    df = pd.DataFrame({"region": ["W", "E"], "revenue": [1, 2], "churn": [0, 1]})
    art = ArtifactNode("a1", 0, "sql_executor", {}, ArtifactType.DATAFRAME, df,
                       schema={"columns": list(df.columns)})
    out = p.fragment(art, form="slice", fragment_spec="columns region,churn")
    assert "region" in out and "churn" in out and "revenue" not in out.split("\n")[1]


def test_dataframe_fragment_rows():
    p = DataAnalyticsProtocol()
    from syringe.core.types import ArtifactNode, ArtifactType
    df = pd.DataFrame({"x": list(range(20))})
    art = ArtifactNode("a1", 0, "sql_executor", {}, ArtifactType.DATAFRAME, df,
                       schema={"columns": ["x"]})
    out = p.fragment(art, form="slice", fragment_spec="rows 0-2")
    assert "3 rows" in out


# --- turn-selector empty -> embedding fallback (conversational recall fix) ---

def test_turn_selector_fallback_injects_when_llm_returns_empty():
    """On fact-recall over dialogue the selector LLM can wrongly return []. When the
    router already found a relevant cluster, the backstop must inject top-k similar
    turns instead of nothing (the bug the trace log exposed: n_selected=0)."""
    import numpy as np
    from syringe.schemas import TurnSelectionDecision
    from syringe.llm import StubRetrievalLLM
    from syringe.operations.retrieval.turn_selector import run_turn_selector

    class _EmptySelectorLLM(StubRetrievalLLM):
        def generate_structured(self, prompt, schema, max_tokens=1024):
            if schema is TurnSelectionDecision:
                return TurnSelectionDecision(selections=[])  # force the bad case
            return super().generate_structured(prompt, schema, max_tokens)

    # The backstop is OFF by default (it fired 0 times in 3,349 recorded draws),
    # so this test — which is ABOUT the backstop — enables it explicitly.
    s = Syringe(DataAnalyticsProtocol(), HashingEmbeddingModel(dim=256),
                SyringeConfig(generate_summaries=False, turn_selector_fallback_k=3),
                retrieval_llm=_EmptySelectorLLM())
    for i in range(5):
        s.inject(user_query=f"Caroline mentioned fact number {i} about her life",
                 agent_response="")
    cluster_ids = list(s.clusters.keys())
    q = "What did Caroline say about her life?"
    q_emb = s.embedding_model.embed(q)
    dec = run_turn_selector(q, q_emb, cluster_ids, s)
    # backstop fired: non-empty, capped at fallback_k, with the fallback reasoning
    assert 1 <= len(dec.selections) <= s.config.turn_selector_fallback_k
    assert all("fallback" in sel.reasoning for sel in dec.selections)


def test_cluster_router_fallback_injects_when_llm_rejects_all_clusters():
    """At higher accumulation N the router can reject the correct on-topic cluster
    because its lossy summary omits the queried fact (trace: cluster_ids=[] ->
    injected_turns=0, recall collapses to 0.00). When clusters exist and memory is
    needed, the embedding-nearest backstop must route + inject instead of nothing."""
    from syringe.schemas import ClusterRouteDecision, RecencyDecision
    from syringe.llm import StubRetrievalLLM

    class _RejectAllRouterLLM(StubRetrievalLLM):
        def generate_structured(self, prompt, schema, max_tokens=1024):
            if schema is ClusterRouteDecision:
                return ClusterRouteDecision(cluster_ids=[], reasoning="summary omits fact")
            if schema is RecencyDecision:
                return RecencyDecision(needs_memory=True, sufficient_in_recent=False,
                                       recent_turn_ids=[], reasoning="need deep")
            return super().generate_structured(prompt, schema, max_tokens)

    s = Syringe(DataAnalyticsProtocol(), HashingEmbeddingModel(dim=256),
                SyringeConfig(generate_summaries=False),
                retrieval_llm=_RejectAllRouterLLM())
    for i in range(6):
        s.inject(user_query=f"Caroline mentioned fact number {i} about her life",
                 agent_response="")
    dose = s.draw("What did Caroline say about her life?")
    # backstop fired: the router returned [] but memory was still injected
    assert dose.metadata["used_memory"] is True, \
        "router-[] fallback must inject, not return empty"
    assert dose.to_string() != ""


def test_router_returning_nothing_is_final_no_embedding_backstop():
    """Routing is an LLM decision. When the router declines every cluster the
    cascade must NOT reach for an embedding-nearest backstop -- that silently
    overruled the only stage authorised to route. The draw falls back to the
    recent window (here disabled) and injects no retrieved turns."""
    from syringe.schemas import ClusterRouteDecision
    from syringe.llm import StubRetrievalLLM

    class _RouterPicksNothing(StubRetrievalLLM):
        def generate_structured(self, prompt, schema, max_tokens=1024):
            # The v4 read-path router asks for _RouteDecision, NOT the legacy
            # ClusterRouteDecision -- stubbing the latter never fires and the
            # base stub then routes to every cluster.
            if schema.__name__ in ("_RouteDecision", "ClusterRouteDecision"):
                return schema(resolved_query=prompt[:0], query_entities=[],
                              cluster_ids=[], reasoning="picks nothing")
            return super().generate_structured(prompt, schema, max_tokens)

    s = Syringe(DataAnalyticsProtocol(), HashingEmbeddingModel(dim=256),
                SyringeConfig(generate_summaries=False, query_enrich_recent_k=0,
                              always_include_recent_k=0),
                retrieval_llm=_RouterPicksNothing())
    for i in range(8):
        s.inject(user_query=f"topic alpha discussion point {i}", agent_response="")
    for i in range(8):
        s.inject(user_query=f"different beta subject matter {i}", agent_response="")
    dose = s.draw("tell me about topic alpha discussion point 1")
    assert not dose.referenced_turn_ids, (
        f"router declined every cluster, so nothing should be retrieved; "
        f"got {dose.referenced_turn_ids}")


def test_adjacency_expansion_pulls_neighbors():
    """A selected turn's +-k temporal neighbors are pulled in (free locality)."""
    from syringe.schemas import TurnSelectionDecision, TurnSelection
    from syringe.llm import StubRetrievalLLM

    class _SelectTurn5(StubRetrievalLLM):
        # Router is left to the stub's default (routes to every cluster) so this
        # test measures adjacency expansion, not the routing path.
        def generate_structured(self, prompt, schema, max_tokens=1024):
            if schema is TurnSelectionDecision:
                return TurnSelectionDecision(
                    selections=[TurnSelection(turn_id=5, reasoning="match")])
            return super().generate_structured(prompt, schema, max_tokens)

    s = Syringe(DataAnalyticsProtocol(), HashingEmbeddingModel(dim=256),
                SyringeConfig(generate_summaries=False, adjacency_expand_k=1,
                              query_enrich_recent_k=0,
                              always_include_recent_k=0),
                retrieval_llm=_SelectTurn5())
    for i in range(10):
        s.inject(user_query=f"turn {i} content", agent_response="")
    dose = s.draw("anything matching turn 5")
    refs = set(dose.referenced_turn_ids)
    # turn 5 plus its neighbors 4 and 6
    assert {4, 5, 6} <= refs, f"adjacency should pull 4,5,6; got {refs}"


def test_turn_selector_fallback_noop_when_no_candidates():
    import numpy as np
    from syringe.llm import StubRetrievalLLM
    from syringe.operations.retrieval.turn_selector import run_turn_selector
    s = Syringe(DataAnalyticsProtocol(), HashingEmbeddingModel(dim=256),
                SyringeConfig(), retrieval_llm=StubRetrievalLLM())
    # no turns injected -> no candidates -> empty, no crash
    dec = run_turn_selector("q", s.embedding_model.embed("q"), [], s)
    assert dec.selections == []


# --- turn summary must not degenerate on conversational (no tool/response) turns ---

def test_turn_summary_conversational_no_meta_reply():
    """convmem turns have no tools and no response. The summary prompt must NOT
    include empty 'Tools used:'/'Response:' scaffolding (which made the LLM reply
    'please provide the content...', poisoning the router/gate that read it)."""
    from syringe.operations.summarization import Summarizer
    from syringe.core.config import SyringeConfig

    class _MetaIfEmptyScaffold:
        def generate(self, prompt, max_tokens=100):
            # degenerate ONLY if shown empty Tools/Response lines (the old bug)
            if "Tools used: \n" in prompt or "Response: \n" in prompt:
                return "Please provide the content of the Tools and Response sections."
            return "Caroline attended an LGBTQ support group."

    s = Summarizer(_MetaIfEmptyScaffold(), SyringeConfig())
    out = s.turn_summary("Caroline: I went to a LGBTQ support group.", [], "")
    assert "provide the content" not in out.lower()
    assert "caroline" in out.lower()


def test_turn_summary_meta_reply_guard_falls_back_to_utterance():
    from syringe.operations.summarization import Summarizer
    from syringe.core.config import SyringeConfig

    class _AlwaysMeta:
        def generate(self, prompt, max_tokens=100):
            return "Please provide the content so I can summarize."

    s = Summarizer(_AlwaysMeta(), SyringeConfig())
    out = s.turn_summary("Melanie: I painted a lake sunrise last year.", [], "")
    # guard kicks in -> raw utterance, never the meta-reply
    assert "provide the content" not in out.lower()
    assert "painted a lake sunrise" in out


# --- Win 1: linked-list spine + inter-cluster reference links + traversal ----

def test_linked_list_spine_chains_turns():
    """Win 1a: prev/next pointers form the linear conversation order, robust to
    clustering."""
    s = Syringe(DataAnalyticsProtocol(), HashingEmbeddingModel(dim=256),
                SyringeConfig(generate_summaries=False),
                retrieval_llm=StubRetrievalLLM())
    for i in range(4):
        s.inject(user_query=f"turn {i}", agent_response="")
    chain, tid = [], 0
    while tid is not None:
        chain.append(tid)
        tid = s.turns[tid].next_turn_id
    assert chain == [0, 1, 2, 3]
    assert s.turns[0].prev_turn_id is None and s.turns[3].next_turn_id is None
    assert s.turns[2].prev_turn_id == 1 and s.turns[2].next_turn_id == 3


def test_reference_links_are_bidirectional_cross_cluster_and_verified():
    """Win 1b/1d: at most one outgoing link per turn, only to a DIFFERENT
    cluster, only after Stage 2's LLM verifies it — bidirectional when formed."""
    from syringe.core.types import TurnNode
    from syringe.schemas import ReferenceLinkVerification

    class _AlwaysVerify(StubRetrievalLLM):
        def generate_structured(self, prompt, schema, max_tokens=1024):
            if schema is ReferenceLinkVerification:
                return ReferenceLinkVerification(is_reference=True, reasoning="test")
            return super().generate_structured(prompt, schema, max_tokens)

    s = Syringe(DataAnalyticsProtocol(), HashingEmbeddingModel(dim=256),
                SyringeConfig(generate_summaries=False, reference_similarity_threshold=0.1),
                retrieval_llm=_AlwaysVerify())
    emb = HashingEmbeddingModel(dim=256)
    # 0 and 2 are near-identical text (high similarity) but placed in DIFFERENT
    # clusters by construction — same setup the old single-stage mechanism would
    # have linked regardless of cluster; here it must still link (Stage 1 clears
    # threshold, Stage 2 confirms), but 0 and 1 (same cluster) must NOT.
    s.turns[0] = TurnNode(turn_id=0, user_query="Caroline LGBTQ support group",
                          user_query_embedding=emb.embed("Caroline LGBTQ support group"),
                          cluster_id="cluster_0")
    s.turns[1] = TurnNode(turn_id=1, user_query="Caroline LGBTQ support group notes",
                          user_query_embedding=emb.embed("Caroline LGBTQ support group notes"),
                          cluster_id="cluster_0")  # same cluster as 0: not a candidate
    s.turns[2] = TurnNode(turn_id=2, user_query="Caroline LGBTQ support group again",
                          user_query_embedding=emb.embed("Caroline LGBTQ support group again"),
                          cluster_id="cluster_1")  # different cluster: eligible

    s._wire_reference_link(s.turns[2])

    assert s.turns[2].references == [0], "should link to the cross-cluster candidate only"
    assert 1 not in s.turns[2].references, "same-cluster turn must never be a candidate"
    assert 2 in s.turns[0].references, "the link must be bidirectional"
    assert not s.turns[1].references, "same-cluster turn gets no link at all"


def test_reference_link_rejected_when_stage2_declines():
    """Stage 2 can veto a Stage-1 candidate: no link forms even though the
    embedding similarity cleared threshold."""
    from syringe.core.types import TurnNode
    from syringe.schemas import ReferenceLinkVerification

    class _AlwaysReject(StubRetrievalLLM):
        def generate_structured(self, prompt, schema, max_tokens=1024):
            if schema is ReferenceLinkVerification:
                return ReferenceLinkVerification(is_reference=False, reasoning="superficial")
            return super().generate_structured(prompt, schema, max_tokens)

    s = Syringe(DataAnalyticsProtocol(), HashingEmbeddingModel(dim=256),
                SyringeConfig(generate_summaries=False, reference_similarity_threshold=0.1),
                retrieval_llm=_AlwaysReject())
    emb = HashingEmbeddingModel(dim=256)
    s.turns[0] = TurnNode(turn_id=0, user_query="Caroline LGBTQ support group",
                          user_query_embedding=emb.embed("Caroline LGBTQ support group"),
                          cluster_id="cluster_0")
    s.turns[1] = TurnNode(turn_id=1, user_query="Caroline LGBTQ support group again",
                          user_query_embedding=emb.embed("Caroline LGBTQ support group again"),
                          cluster_id="cluster_1")

    s._wire_reference_link(s.turns[1])

    assert not s.turns[1].references, "Stage 2 rejection must produce no link"
    assert not s.turns[0].references


def test_iteration2_expansion_reaches_sibling_cluster_evidence_when_judged_useful():
    """Win 1c (rebuilt): a selected turn's cross-cluster reference is pulled in
    as an iteration-2 candidate and, when the second turn-selector call judges
    it useful for the query, folded into the final dose."""
    from syringe.core.types import TurnNode
    from syringe.schemas import (
        ReferenceLinkVerification, TurnSelectionDecision, TurnSelection,
    )

    iteration_count = {"n": 0}

    class _Ctl(StubRetrievalLLM):
        def generate_structured(self, prompt, schema, max_tokens=1024):
            if schema is ReferenceLinkVerification:
                return ReferenceLinkVerification(is_reference=True, reasoning="test")
            if schema is TurnSelectionDecision:
                iteration_count["n"] += 1
                if iteration_count["n"] == 1:
                    # iteration 1: select the seed turn only
                    return TurnSelectionDecision(
                        selections=[TurnSelection(turn_id=0, reasoning="seed")])
                # iteration 2: accept whatever cross-cluster candidate is offered
                import re
                ids = [int(x) for x in re.findall(r"Turn (\d+):", prompt)]
                return TurnSelectionDecision(
                    selections=[TurnSelection(turn_id=i, reasoning="judged useful")
                               for i in ids])
            return super().generate_structured(prompt, schema, max_tokens)

    s = Syringe(DataAnalyticsProtocol(), HashingEmbeddingModel(dim=256),
                SyringeConfig(generate_summaries=False, reference_similarity_threshold=0.1,
                              adjacency_expand_k=0, always_include_recent_k=0,
                              query_enrich_recent_k=0),
                retrieval_llm=_Ctl())
    emb = HashingEmbeddingModel(dim=256)
    s.turns[0] = TurnNode(turn_id=0, user_query="Caroline LGBTQ support group",
                          user_query_embedding=emb.embed("Caroline LGBTQ support group"),
                          cluster_id="cluster_0")
    s.turns[1] = TurnNode(turn_id=1, user_query="Caroline LGBTQ support group meeting",
                          user_query_embedding=emb.embed("Caroline LGBTQ support group meeting"),
                          cluster_id="cluster_1")
    s.clusters["cluster_0"] = __import__("syringe.core.types", fromlist=["TopicCluster"]).TopicCluster(
        cluster_id="cluster_0", label="caroline", turn_ids=[0])
    s.clusters["cluster_1"] = __import__("syringe.core.types", fromlist=["TopicCluster"]).TopicCluster(
        cluster_id="cluster_1", label="caroline meeting", turn_ids=[1])

    s._wire_reference_link(s.turns[1])
    assert 0 in s.turns[1].references, "seed turn should have a link to expand via"

    refs = set(s.draw("Caroline LGBTQ").referenced_turn_ids)
    assert 0 in refs and 1 in refs, f"iteration 2 should pull in the linked sibling; got {refs}"
    assert iteration_count["n"] == 2, "turn selector should run exactly twice (iteration 1 + 2)"


def test_iteration2_expansion_skipped_when_no_reference_candidates():
    """No cross-cluster reference on the selected turn -> iteration 2 makes no
    extra call and the dose is unchanged from iteration 1 alone."""
    from syringe.schemas import TurnSelectionDecision, TurnSelection

    call_count = {"n": 0}

    class _Ctl(StubRetrievalLLM):
        def generate_structured(self, prompt, schema, max_tokens=1024):
            if schema is TurnSelectionDecision:
                call_count["n"] += 1
            return super().generate_structured(prompt, schema, max_tokens)

    s = Syringe(DataAnalyticsProtocol(), HashingEmbeddingModel(dim=256),
                SyringeConfig(generate_summaries=False, adjacency_expand_k=0,
                              always_include_recent_k=0, query_enrich_recent_k=0),
                retrieval_llm=_Ctl())
    s.inject(user_query="Caroline LGBTQ support group", agent_response="")

    s.draw("Caroline LGBTQ")
    assert call_count["n"] == 1, "no reference candidates -> turn selector runs once, not twice"


def test_query_enrichment_layer_fuses_recent_context():
    """Win 2: _enrich_query prepends recent-turn text to an anaphoric query, reused
    for both dense embedding and BM25. The clean query is preserved within it."""
    from syringe.operations.retrieval.retriever import Retriever
    s = Syringe(DataAnalyticsProtocol(), HashingEmbeddingModel(dim=256),
                SyringeConfig(generate_summaries=False, query_enrich_recent_k=2),
                retrieval_llm=StubRetrievalLLM())
    for t in ["Caroline mentioned her counseling career", "Bob went fishing"]:
        s.inject(user_query=t, agent_response="")
    enriched = Retriever()._enrich_query("what did she pursue?", [0, 1], s)
    assert "what did she pursue?" in enriched and "Caroline" in enriched
    # k=0 disables enrichment -> clean query unchanged
    s.config.query_enrich_recent_k = 0
    assert Retriever()._enrich_query("q", [0, 1], s) == "q"


def test_turn_metadata_extraction_cheap_no_llm():
    """Win 3: cheap extractive entities + keyphrases (no LLM), and the multi-vector
    enriched-key embedding is set at ingest."""
    from syringe.operations.metadata import extract_turn_metadata, build_enriched_key
    ents, kps = extract_turn_metadata(
        "Caroline went to a LGBTQ support group and plays a Yamaha FG800")
    assert "Caroline" in ents and "LGBTQ" in ents and "Yamaha FG800" in ents
    assert kps  # some keyphrases
    key = build_enriched_key("base text", ents, kps)
    assert "entities:" in key and "keyphrases:" in key

    s = Syringe(DataAnalyticsProtocol(), HashingEmbeddingModel(dim=256),
                SyringeConfig(generate_summaries=False, extract_metadata=True),
                retrieval_llm=StubRetrievalLLM())
    s.inject(user_query="Caroline went to a LGBTQ support group", agent_response="")
    t = s.turns[0]
    assert t.entities and t.enriched_key_embedding is not None


def test_metadata_disabled_leaves_turn_bare():
    s = Syringe(DataAnalyticsProtocol(), HashingEmbeddingModel(dim=256),
                SyringeConfig(generate_summaries=False, extract_metadata=False),
                retrieval_llm=StubRetrievalLLM())
    s.inject(user_query="Caroline LGBTQ", agent_response="")
    t = s.turns[0]
    assert t.entities == [] and t.enriched_key_embedding is None
