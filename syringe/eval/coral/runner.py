"""CORAL runner — conversational-retrieval recall@k under interference.

The task: at each gold-annotated turn, form a RETRIEVAL QUERY from the
conversation so far and retrieve from the 200K-passage corpus (BM25). The
context-management condition is the only variable — the retriever is fixed —
so recall@k isolates how well each condition recovers the turn's thread:

  raw            question only (no context; lower bound)
  full_history   every prior turn + question
  recent_window  last-k turns + question
  syringe        Syringe ingests the stream; the query is the v4 router's
                 resolved_query (+ query entities) — memory-informed rewriting
  gold_rewrite   the benchmark's human-quality standalone rewrite (upper bound)

Interleaved sessions (group_size source conversations woven round-robin) make
recent_window actively misleading (neighbors are other topics) — the
interference regime the paper's thesis lives on.

DRAW POLICY (harness contract, ENGINEERING.md rule 5): every turn is INGESTED
(memory stays complete), but draws fire only on gold-annotated turns — the
draw is the measurement here, and drawing on unannotated turns is API spend
with zero metric value. This is a documented protocol choice, not a
sequencing bug; the captured sequence legitimately shows I-runs between draws.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .loader import CoralSession, CoralTurn


# --------------------------------------------------------------------------- #
# Fixed retriever (BM25 over the passage corpus)
# --------------------------------------------------------------------------- #

_TOK = re.compile(r"[a-z0-9']+")
_CURLY_QUOTES = str.maketrans({"’": "'", "‘": "'"})


def _tok(text: str) -> List[str]:
    # Normalize typographic apostrophes (’) to straight ('): LLM-generated text
    # (resolved queries, entities) defaults to curly quotes, and without this
    # normalization "Harris's" tokenizes as one discriminative token but
    # "Harris’s" splits into "harris" + "s", silently destroying the BM25
    # signal on any possessive of a corpus-rare name.
    return _TOK.findall((text or "").translate(_CURLY_QUOTES).lower())


class BM25Index:
    """Vectorized Okapi BM25 over a scipy CSR doc-term matrix.

    rank_bm25's per-query get_scores is O(corpus) in Python — ~minutes/query at
    200K passages. Here scoring is one sparse-column gather per query term
    (milliseconds), and the built index is cached to disk beside the corpus so
    repeat runs skip the ~1-2 min build."""

    K1, B = 1.5, 0.75

    def __init__(self, corpus: Dict[str, str], cache_path: str | None = None):
        import numpy as np
        import pickle
        if cache_path and os.path.exists(cache_path):
            with open(cache_path, "rb") as f:
                state = pickle.load(f)
            self.pids, self.vocab, self.idf, self.tf, self.norm = state
            return
        from scipy.sparse import csr_matrix
        self.pids = list(corpus.keys())
        self.vocab: Dict[str, int] = {}
        indptr, indices, data = [0], [], []
        doc_lens = []
        for pid in self.pids:
            counts: Dict[int, int] = {}
            toks = _tok(corpus[pid])
            doc_lens.append(len(toks))
            for t in toks:
                tid = self.vocab.setdefault(t, len(self.vocab))
                counts[tid] = counts.get(tid, 0) + 1
            indices.extend(counts.keys())
            data.extend(counts.values())
            indptr.append(len(indices))
        n_docs = len(self.pids)
        tf = csr_matrix((data, indices, indptr), dtype=np.float32,
                        shape=(n_docs, len(self.vocab))).tocsc()
        doc_lens = np.asarray(doc_lens, dtype=np.float32)
        avgdl = max(1.0, float(doc_lens.mean()))
        # Okapi idf (floored at 0 to avoid negative common-term scores).
        df = np.diff(tf.indptr)
        self.idf = np.maximum(
            0.0, np.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)).astype(np.float32)
        # Per-doc length normalization denominator component.
        self.norm = (self.K1 * (1.0 - self.B + self.B * doc_lens / avgdl)).astype(np.float32)
        self.tf = tf
        if cache_path:
            import pickle
            with open(cache_path, "wb") as f:
                pickle.dump((self.pids, self.vocab, self.idf, self.tf, self.norm), f)

    def search(self, query: str, k: int = 20) -> List[str]:
        import numpy as np
        scores = np.zeros(len(self.pids), dtype=np.float32)
        for t in set(_tok(query)):
            tid = self.vocab.get(t)
            if tid is None:
                continue
            col = self.tf.getcol(tid)
            rows = col.indices
            f = col.data
            scores[rows] += self.idf[tid] * f * (self.K1 + 1.0) / (f + self.norm[rows])
        top = np.argpartition(scores, -k)[-k:]
        top = top[np.argsort(scores[top])[::-1]]
        return [self.pids[i] for i in top]


# --------------------------------------------------------------------------- #
# Context-management conditions -> retrieval query
# --------------------------------------------------------------------------- #

class QueryContext:
    """Contract: observe every turn in stream order; produce a retrieval query
    for the current question BEFORE its turn is recorded."""

    def reset(self) -> None: ...

    def query(self, turn: CoralTurn) -> str:
        return turn.question

    def record(self, turn: CoralTurn) -> None: ...


class RawQuestion(QueryContext):
    pass


class FullHistory(QueryContext):
    def __init__(self, max_chars: int = 8000):
        self.max_chars = max_chars
        self._hist: List[str] = []

    def reset(self):
        self._hist = []

    def query(self, turn: CoralTurn) -> str:
        ctx = " ".join(self._hist)[-self.max_chars:]
        return f"{ctx} {turn.question}".strip()

    def record(self, turn: CoralTurn):
        self._hist.append(f"{turn.question} {turn.response}")


class RecentWindow(QueryContext):
    def __init__(self, k: int = 3):
        self.k = k
        self._hist: List[str] = []

    def reset(self):
        self._hist = []

    def query(self, turn: CoralTurn) -> str:
        ctx = " ".join(self._hist[-self.k:])
        return f"{ctx} {turn.question}".strip()

    def record(self, turn: CoralTurn):
        self._hist.append(f"{turn.question} {turn.response}")


class GoldRewrite(QueryContext):
    def query(self, turn: CoralTurn) -> str:
        return turn.gold_rewrite or turn.question


_FRAMEWORK_RESOLVE_PROMPT = """You are resolving a conversational question into a \
self-contained search query.

The question below may use pronouns or ellipsis referring to earlier parts of a \
conversation. MEMORY holds what a memory system retrieved about that earlier \
conversation. Rewrite the question so it stands alone: replace pronouns and \
vague references with the specific entities/topics they refer to, based ONLY on \
MEMORY. Keep it one sentence. If MEMORY does not disambiguate the question, \
return the question unchanged. Output ONLY the rewritten query, no preamble.

MEMORY:
{memory}

QUESTION: {question}

Standalone query:"""


class FrameworkQuery(QueryContext):
    """A memory FRAMEWORK as the query-former — the missing baseline arm.

    Parity design: SyringeQuery's retrieval query comes from memory-informed
    resolution (the router resolves the question over the routed memory).
    Frameworks don't resolve queries natively, so each gets the SAME explicit
    resolution step: ingest every exchange into the framework; at question
    time, fetch its memory context for the raw question and have a resolver
    LLM rewrite the question standalone from that context. The only variable
    left is WHAT each memory system retrieved — which is the comparison.

    ``make_memory``: zero-arg factory -> object with add_turns(messages) and
    context(query=...) (the memory_baselines wrappers). ``resolver_llm``: an
    LLMInterface for the rewrite (match the run's provider). Failure of either
    piece degrades to the raw question — never crashes the sweep."""

    def __init__(self, make_memory, resolver_llm, name: str = "framework"):
        self._make_memory = make_memory
        self._llm = resolver_llm
        self.name = name
        self._mem = None

    def reset(self):
        self._mem = self._make_memory()

    def query(self, turn: CoralTurn) -> str:
        try:
            try:
                ctx = self._mem.context(query=turn.question) or ""
            except TypeError:  # recall-first stores expose context() w/o query
                ctx = self._mem.context() or ""
        except Exception:
            ctx = ""
        if not ctx.strip():
            return turn.question
        try:
            resolved = self._llm.generate(
                _FRAMEWORK_RESOLVE_PROMPT.format(memory=ctx[:6000],
                                                 question=turn.question),
                max_tokens=128).strip()
            # Guard against chatty models: a resolution is one shortish line.
            if resolved and len(resolved) < 500 and "\n\n" not in resolved:
                return resolved
        except Exception:
            pass
        return turn.question

    def record(self, turn: CoralTurn):
        try:
            self._mem.add_turns([
                {"role": "user", "content": turn.question},
                {"role": "assistant", "content": turn.response or ""},
            ])
        except Exception:
            pass  # a failed ingest must not kill the sweep


class _LangMemAdapter:
    """LangMemSummarizer -> add_turns/context shape for FrameworkQuery.
    LangMem is a running-summary system: context = its summary of everything
    ingested so far (query-independent, like its other harness adapters)."""

    def __init__(self, model_name: str, max_tokens: int = 3000):
        from ..memory_baselines import LangMemSummarizer
        self._s = LangMemSummarizer(model_name=model_name, max_tokens=max_tokens)
        self._messages: list = []

    def add_turns(self, messages):
        self._messages.extend(messages)

    def context(self, query=None):
        if not self._messages:
            return ""
        return self._s.summarize_to_text(self._messages)


class _ReSumAdapter:
    """ReSumSummarizer -> add_turns/context shape. ReSum is query-aware by
    design (summarize(question, conversation)), so it gets the query."""

    def __init__(self, llm, max_summary_tokens: int = 512):
        from ..memory_baselines import ReSumSummarizer
        self._s = ReSumSummarizer(llm, max_summary_tokens)
        self._lines: list = []

    def add_turns(self, messages):
        for m in messages:
            c = (m.get("content") or "").strip()
            if c:
                self._lines.append(f"{m.get('role', 'user')}: {c}")

    def context(self, query=None):
        if not self._lines:
            return ""
        return self._s.summarize(query or "", "\n".join(self._lines))


class SyringeQuery(QueryContext):
    """Syringe as the query-former: ingest the stream; at question time the v4
    router resolves the question to self-contained form over the routed memory.
    Uses draw() so the full read path (routing + resolution) runs.

    The retrieval query is assembled from three parts, all produced by core:

        resolved_query + query_entities + cluster_entities

    The third is topical grounding — the standing subject of the thread the
    router selected — and it is what resolution alone does not supply.
    Resolution fixes *reference* ("the other one" -> "the second invoice") but
    faithfully rewrites only the question, so a thread anchor that the question
    never states ("...the track Singappenney" without "from the movie Bigil")
    is absent, and a lexical retriever cannot match a term it never sees.

    Measured on CORAL interleaved against the frozen BM25 index: resolution +
    query-entities reach recall@10 0.372 where an oracle standalone rewrite
    reaches 0.548, and re-adding only the dropped terms scores 0.563 — i.e. the
    whole gap is missing anchors, not noise (adding Syringe's surplus entities
    on top of the oracle does not hurt it, 0.566). Feeding back the routed
    cluster's own entities closes ~45% of that gap, 0.372 -> 0.451.

    ``cluster_entities`` is computed in core and carried on the RouteTrace, so
    this harness consumes the same grounding any consumer of a draw() gets; see
    ``RouteTrace.cluster_entities`` and ``config.cluster_entity_budget``."""

    def __init__(self, embedding_model, config, summary_llm=None,
                 reasoning_llm=None, observe_label: Optional[str] = None,
                 use_entities: bool = True):
        self._embed = embedding_model
        self._config = config
        self._summary_llm = summary_llm
        self._reasoning_llm = reasoning_llm
        self._observe_label = observe_label
        # Ablation arm (syringe_no_entities): retrieval query = resolved_query
        # only, no query-entity expansion — attributes how much of the win is
        # resolution vs exact-term expansion.
        self.use_entities = use_entities
        self.sg = None

    def reset(self):
        from syringe import Syringe
        from syringe.protocols.research import ResearchProtocol
        self.sg = Syringe(protocol=ResearchProtocol(),
                          embedding_model=self._embed, config=self._config,
                          summary_llm=self._summary_llm,
                          reasoning_llm=self._reasoning_llm,
                          observe_label=self._observe_label)

    def query(self, turn: CoralTurn) -> str:
        dose = self.sg.draw(turn.question)
        rt = (dose.metadata or {}).get("route_trace")
        resolved = (getattr(rt, "resolved_query", None) or turn.question).strip()
        if not self.use_entities:
            return resolved
        parts = [resolved, *(getattr(rt, "query_entities", []) or [])]
        # Topical anchors of the routed cluster(s) — computed in core, carried on
        # the RouteTrace. Set config.cluster_entity_budget=0 for the ablation arm.
        parts += (getattr(rt, "cluster_entities", None) or [])
        return " ".join(p for p in parts if p).strip()

    def record(self, turn: CoralTurn):
        self.sg.inject(turn.question, agent_response=turn.response)


# --------------------------------------------------------------------------- #
# Eval loop
# --------------------------------------------------------------------------- #

@dataclass
class CoralResult:
    condition: str
    n_scored: int = 0
    recall: Dict[int, float] = field(default_factory=dict)
    mrr: float = 0.0
    details: List[dict] = field(default_factory=list)

    def __str__(self):
        rec = " ".join(f"r@{k}={v:.3f}" for k, v in sorted(self.recall.items()))
        return f"{self.condition:>14} | {rec} | mrr={self.mrr:.3f} | n={self.n_scored}"


def _progress_path(out_path: Optional[str], condition: str) -> Optional[str]:
    """Sidecar checkpoint for one condition's in-progress sweep, next to --out."""
    if not out_path:
        return None
    base = out_path[:-5] if out_path.endswith(".json") else out_path
    return f"{base}.{condition}.progress.json"


def run_condition(name: str, ctx: QueryContext, sessions: List[CoralSession],
                  index: BM25Index, ks=(5, 10, 20), verbose: bool = True,
                  checkpoint_path: Optional[str] = None) -> CoralResult:
    """Score a condition over ``sessions``, checkpointing PER SESSION.

    ``checkpoint_path`` (a sidecar progress file) makes a pause/crash mid-sweep
    resume at the next unscored SESSION instead of restarting the whole
    condition from scratch. Session granularity (not per-turn) is deliberate:
    ``ctx.reset()`` fires at each session boundary, so state is clean there;
    resuming mid-session would require restoring the memory's mid-session
    internal state, which the framework baselines don't expose. On full
    completion the caller finalizes the CoralResult and prunes the sidecar.
    """
    import json as _json
    import os as _os
    res = CoralResult(condition=name)
    hits = {k: 0.0 for k in ks}
    rr_sum = 0.0
    start_si = 0

    # resume from the sidecar if present
    if checkpoint_path and _os.path.exists(checkpoint_path):
        try:
            with open(checkpoint_path) as _f:
                ck = _json.load(_f)
            start_si = int(ck.get("sessions_done", 0))
            res.n_scored = int(ck.get("n_scored", 0))
            res.details = ck.get("details", [])
            hits = {int(k): float(v) for k, v in (ck.get("hits") or {}).items()} or hits
            rr_sum = float(ck.get("rr_sum", 0.0))
            if verbose:
                print(f"  [resume] {name}: {start_si}/{len(sessions)} sessions "
                      f"already scored (n_scored={res.n_scored})")
        except Exception as _e:
            print(f"  [resume] {name}: ignoring unreadable checkpoint ({_e}); "
                  f"starting fresh")
            start_si = 0

    def _save_progress(sessions_done: int):
        if not checkpoint_path:
            return
        tmp = checkpoint_path + ".tmp"
        with open(tmp, "w") as _f:
            _json.dump({"condition": name, "sessions_done": sessions_done,
                        "n_scored": res.n_scored, "hits": hits, "rr_sum": rr_sum,
                        "details": res.details}, _f)
        _os.replace(tmp, checkpoint_path)   # atomic: never a half-written ckpt

    from ...observability import emit_agent_exchange
    for si in range(start_si, len(sessions)):
        sess = sessions[si]
        ctx.reset()
        for turn in sess.turns:
            if turn.gold_pids:
                import time as _time
                _t0 = _time.time()
                q = ctx.query(turn)
                top = index.search(q, k=max(ks))
                gold = set(turn.gold_pids)
                for k in ks:
                    hits[k] += len(gold & set(top[:k])) / len(gold)
                rank = next((i + 1 for i, p in enumerate(top) if p in gold), None)
                rr_sum += (1.0 / rank) if rank else 0.0
                res.n_scored += 1
                res.details.append({
                    "sample_id": turn.sample_id, "session": sess.session_id,
                    "query": q[:300], "gold": sorted(gold),
                    "top10": top[:10], "rank": rank,
                })
                # Observability: one span per scored retrieval, so CORAL baselines
                # land captured content in the store like convmem/cosql do (else
                # observed_baseline_session creates an EMPTY session -> nothing to
                # show in the UI). input=the query the condition formed;
                # output=the retrieval result (gold-hit rank + top pids).
                emit_agent_exchange(
                    "coral", q,
                    f"rank={rank} top10={top[:10]}", started_at=_t0,
                    condition=name, question=turn.question,
                    gold=sorted(gold), rank=rank,
                )
            ctx.record(turn)
        # checkpoint AFTER each fully-scored session (memory is about to reset)
        _save_progress(si + 1)
        if verbose:
            r10 = hits.get(10, 0.0) / max(1, res.n_scored)
            print(f"  [{si + 1}/{len(sessions)}] {name}: "
                  f"scored={res.n_scored} r@10={r10:.3f}")
    n = max(1, res.n_scored)
    res.recall = {k: hits[k] / n for k in ks}
    res.mrr = rr_sum / n
    return res
