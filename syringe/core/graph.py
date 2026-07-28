"""Syringe: the top-level session-memory object.

Public surface:
    draw(user_query) -> Dose          # before a turn: assemble context
    inject(...) -> TurnNode           # after a turn: ingest it
    get_session_overview(), get_turn(), get_artifact(), get_lineage()
    serialize() / deserialize()
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from ..embeddings.base import EmbeddingModel
from ..llm.base import LLMInterface
from ..llm.extractive import ExtractiveLLM
from ..operations.summarization import Summarizer
from ..protocols.base import Protocol
from ..utils.similarity import cosine_similarity
from ..utils.tokens import count_tokens
from .config import SyringeConfig
from .edges import Edge, EdgeType
from .types import (
    ArtifactNode,
    Dose,
    ToolCallRecord,
    TopicCluster,
    TurnNode,
)


class Syringe:
    def __init__(
        self,
        protocol: Protocol,
        embedding_model: EmbeddingModel,
        config: Optional[SyringeConfig] = None,
        llm: Optional[LLMInterface] = None,
        summary_llm: Optional[LLMInterface] = None,
        reasoning_llm: Optional[LLMInterface] = None,
        retrieval_llm: Optional[LLMInterface] = None,
        session_id: Optional[str] = None,
        observe: Optional[bool] = None,
        observe_label: Optional[str] = None,
    ):
        """Two-tier LLM routing (v3):

        - ``summary_llm`` (light): turn/cluster summaries + cheap cascade
          decisions (recency gate, cluster routing & assignment).
        - ``reasoning_llm`` (heavier): turn selection + artifact fragmenting.

        Back-compat: ``llm`` seeds both tiers if the specific ones aren't given;
        ``retrieval_llm`` is an alias that seeds both cascade tiers.

        ``session_id`` identifies this graph instance across observability spans,
        logs, and (optionally) caller-side correlation with an external session.
        Auto-generated (``ses_...``) if not supplied.
        """
        from ..observability import new_id
        self.session_id = session_id or new_id("ses")
        self.protocol = protocol
        self.embedding_model = embedding_model
        self.config = config or SyringeConfig()

        base = llm or ExtractiveLLM()
        self.llm = base
        self.summary_llm = summary_llm or retrieval_llm or base
        self.reasoning_llm = reasoning_llm or retrieval_llm or base
        # Back-compat attribute used by older call sites/tests.
        self.retrieval_llm = self.reasoning_llm

        self.turns: Dict[int, TurnNode] = {}
        self.artifacts: Dict[str, ArtifactNode] = {}
        self.clusters: Dict[str, TopicCluster] = {}
        self.edges: List[Edge] = []
        self.system_messages: List[Any] = []      # session metadata, excluded from memory
        self._observe_buffer: List[Any] = []       # streaming-ingestion buffer (observe/flush)
        self._turn_counter = 0

        # v3 smart-retrieval cascade (spec §6.3-NEW).
        from ..operations.retrieval import Retriever
        self.retriever = Retriever()
        # Summaries use the light tier.
        self.summarizer = Summarizer(self.summary_llm, self.config)

        # Opt-in durable run capture (off by default; SYRINGE_OBSERVE=1 or
        # observe=True). Writes turns/draws/cluster-snapshots to the local
        # SQLite store for the observability UI. Never breaks a run on error.
        self._recorder = None
        from ..observability.recorder import observe_enabled
        if observe_enabled(observe):
            try:
                from ..observability.recorder import Recorder
                self._recorder = Recorder(self, label=observe_label)
            except Exception:
                self._recorder = None

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def draw(self, user_query: str,
             exclude_turn_ids: "Optional[set]" = None) -> Dose:
        """Assemble a context Dose for an upcoming turn (read-only).

        v3: runs the hierarchical LLM retrieval cascade and renders the resulting
        ``Memory`` into a ``Dose``. A self-contained turn yields an empty Dose
        (zero injected memory).

        ``exclude_turn_ids``: turns the CALLER is already showing verbatim
        (e.g. a tool-calling harness's threaded recent-message window). They are
        dropped from the dose after retrieval — dedup happens at READ time so
        ingestion can stay eager/complete (the memory always holds everything;
        the prompt never shows the same turn twice). Artifact fragments whose
        host turn is excluded are dropped with it.

        No turns ingested yet (the very first turn of a session) means there is
        nothing to retrieve by construction — skip the cascade entirely rather
        than spend a retrieval call on an empty graph."""
        if not self.turns:
            return Dose()
        from ..observability import span
        with span("draw", op_id=self._new_op_id(),
                  query=user_query[:200], n_turns=len(self.turns)) as sp:
            memory = self._draw_memory(user_query)
            if exclude_turn_ids:
                excl = set(exclude_turn_ids)
                before = len(memory.items)
                memory.items = [
                    it for it in memory.items
                    if (it.source_turn_id not in excl)
                ]
                if len(memory.items) != before:
                    memory.cascade_trace["window_exclusion"] = (
                        f"dropped {before - len(memory.items)} items already "
                        f"shown verbatim by the caller ({len(excl)} excluded ids)")
            dose = self._memory_to_dose(memory, user_query)
            sp.set(injected_turns=len(dose.referenced_turn_ids),
                  injected_artifacts=len(dose.referenced_artifact_ids),
                  total_tokens=dose.total_tokens)
            if self._recorder is not None:
                self._recorder.on_draw(user_query, dose)
            return dose

    def _new_op_id(self) -> str:
        """Fresh operation id for the current tracer (no-op-safe: works even with
        no active tracer, since observability call sites guard on that)."""
        from ..observability import current_tracer
        t = current_tracer()
        return t.new_op_id() if t is not None else None

    def _draw_memory(self, user_query: str):
        """Run the retrieval cascade once. Shared by draw() and every draw_*
        projection so a single retrieval yields multiple renderings.

        Degrades to an empty Memory (rather than propagating) so a cascade bug
        never takes down a caller's turn — draw() must always return SOME valid
        Dose, even if it's empty."""
        from ..observability import safe_call
        from ..schemas import Memory
        return safe_call(self.retriever.retrieve, user_query, self,
                         fallback=Memory(items=[], used_memory=False),
                         name="retriever.retrieve")

    def _budget_trim(self, memory) -> None:
        """Budget-as-precision: keep memory items, in cascade relevance order,
        until ``context_budget`` is spent; trim the rest. Deterministic (no LLM).

        The cascade is recall-first by design — selector, fallbacks, adjacency,
        links, and completeness all err toward inclusion. This is the single
        precision counterweight: items arrive relevance-ranked (turns sorted by
        the v4 score, then artifact fragments, then completeness back-fills), so
        a greedy fill keeps the best evidence and drops the tail. The recent-k
        window is exempt — it anchors the live thread and its size is the
        caller's knob (always_include_recent_k) — but it does consume budget, so
        retrieved memory shrinks to fit around it. Artifact fragments whose host
        turn was trimmed are dropped with it (no orphaned tool output)."""
        if not getattr(self.config, "enforce_budget", True) or memory.is_empty():
            return
        from ..utils.tokens import count_tokens
        budget = self.config.context_budget
        recent_k = getattr(self.config, "always_include_recent_k", 4)
        ordered = sorted(self.turns.keys())
        recent_set = set(ordered[-recent_k:]) if recent_k > 0 else set()

        turns = [it for it in memory.items if it.kind != "artifact_fragment"]
        frags = [it for it in memory.items if it.kind == "artifact_fragment"]
        exempt = [it for it in turns if it.source_turn_id in recent_set]
        candidates = [it for it in turns if it.source_turn_id not in recent_set]

        spent = sum(count_tokens(it.content) for it in exempt)
        min_keep = max(0, getattr(self.config, "budget_min_keep", 1))


        kept = []
        for it in candidates:
            cost = count_tokens(it.content)
            if spent + cost <= budget or len(kept) < min_keep:
                kept.append(it)
                spent += cost
        kept_ids = {it.source_turn_id for it in exempt} | {it.source_turn_id for it in kept}
        kept_frags = []
        for it in frags:
            if it.source_turn_id is not None and it.source_turn_id not in kept_ids:
                continue  # host turn trimmed -> its tool output goes too
            cost = count_tokens(it.content)
            if spent + cost <= budget:
                kept_frags.append(it)
                spent += cost
        n_dropped = (len(candidates) - len(kept)) + (len(frags) - len(kept_frags))
        # Record WHICH turns the cascade selected and which the budget then
        # dropped. Without this split, a turn missing from the dose is
        # indistinguishable between "the selector never found it" (a recall bug,
        # fixed in retrieval) and "the selector found it and the budget evicted
        # it" (a precision/allocation bug, fixed by budget or ranking) — opposite
        # fixes. Post-hoc dose provenance alone cannot tell them apart, so the
        # ids are captured here, at the only point where both sets exist.
        kept_id_set = {it.source_turn_id for it in kept if it.source_turn_id is not None}
        # selected_turn_ids is recorded by the turn selector (retriever.py) so it
        # survives the narrator path; only fill it here if the cascade never ran.
        memory.cascade_trace.setdefault("selected_turn_ids", sorted(
            {it.source_turn_id for it in turns if it.source_turn_id is not None}))
        memory.cascade_trace["budget_trimmed_turn_ids"] = sorted(
            {it.source_turn_id for it in candidates
             if it.source_turn_id is not None and it.source_turn_id not in kept_id_set})
        if n_dropped:
            memory.cascade_trace["budget_trim"] = (
                f"kept {len(kept)}/{len(candidates)} turns + "
                f"{len(kept_frags)}/{len(frags)} fragments within budget {budget} "
                f"({len(exempt)} recent exempt); dropped {n_dropped}")
        # Preserve original item order (turns relevance-ranked, then fragments).
        keep_set = {id(it) for it in exempt} | {id(it) for it in kept} | \
                   {id(it) for it in kept_frags}
        memory.items = [it for it in memory.items if id(it) in keep_set]

    # Dialogue scaffolding: verbs and fillers that describe HOW something was
    # said rather than what it was about. They come from summary-derived
    # keyphrases ("Caroline greeted Mel and asked how she had been") and carry
    # no routing signal.
    _KEYWORD_STOP = {
        "asked", "shared", "expressed", "said", "mentioned", "greeted", "had",
        "got", "all", "about", "great", "cool", "feel", "been", "have", "being",
        "happened", "doing", "went", "good", "nice", "really", "much", "lot",
        "like", "just", "this", "that", "also", "stated", "sounds", "looks",
        "look", "glad", "any",
    }

    def _refresh_cluster_keywords(self, cluster) -> None:
        """Pool member turns' entities + keyphrases into ``cluster.keywords``.

        Ranked by DISTINCTIVENESS, not raw count. The summary already says what
        the thread is mostly about; keywords exist to say what else it CONTAINS,
        so a term unique to this thread must outrank one the whole session
        shares. Three filters, all deterministic and free:

          1. dialogue scaffolding (``_KEYWORD_STOP``) is dropped outright;
          2. terms carried by >=60% of clusters are dropped as ubiquitous --
             on dialogue benchmarks that is exactly the speaker names, which
             otherwise topped every cluster's list and made them all look alike;
          3. the rest rank by in-cluster count / (1 + number of OTHER clusters
             holding the term).

        Measured on the LoCoMo holdout: cluster_1's list was
        ``support, melanie, group, guts, lgbtq, painting...`` -- with the cap at
        10 the discriminative terms fell off the end, and "What is Caroline's
        identity?" routed elsewhere and missed turn 4. Under this ranking the
        same cluster surfaces ``transgender`` and ``transgender stories``.
        """
        cap = int(getattr(self.config, "cluster_keywords_n", 25))
        if cap <= 0:
            cluster.keywords = []
            return
        from collections import Counter

        def _terms(c, drop=frozenset()):
            cnt = Counter()
            for tid in c.turn_ids:
                t = self.turns.get(tid)
                if t is None:
                    continue
                for raw in (list(getattr(t, "entities", None) or [])
                            + list(getattr(t, "keyphrases", None) or [])):
                    w = (raw or "").strip()
                    k = w.lower()
                    if len(k) < 3 or k in self._KEYWORD_STOP or k in drop:
                        continue
                    cnt[k] += 1
            return cnt

        rough = {c.cluster_id: _terms(c) for c in self.clusters.values()}
        n_clusters = max(1, len(rough))
        ubiquity = Counter()
        for terms in rough.values():
            for w in terms:
                ubiquity[w] += 1
        drop = {w for w, n in ubiquity.items() if n >= 0.6 * n_clusters} \
            if n_clusters >= 3 else set()

        counts = _terms(cluster, drop)
        df = Counter()
        for cid, terms in rough.items():
            if cid == cluster.cluster_id:
                continue
            for w in terms:
                if w not in drop:
                    df[w] += 1

        # Keep the original surface form for display.
        first_seen = {}
        for tid in cluster.turn_ids:
            t = self.turns.get(tid)
            if t is None:
                continue
            for raw in (list(getattr(t, "entities", None) or [])
                        + list(getattr(t, "keyphrases", None) or [])):
                w = (raw or "").strip()
                if w:
                    first_seen.setdefault(w.lower(), w)

        ranked = sorted(counts,
                        key=lambda k: (-(counts[k] / (1.0 + df[k])), -counts[k], k))
        cluster.keywords = [first_seen.get(k, k) for k in ranked[:cap]]

    def _narrated_dose(self, dose: Dose, memory, narrated) -> Dose:
        """Render a NarratedDose into the Dose surface.

        Three sections, in reading order:

          summary    — the narrator's orientation
          turns      — its narration, most-useful-first, provenance preserved
          artifacts  — VERBATIM from the store; the narrator names them but never
                       rewrites them, because paraphrasing a tool result would
                       defeat the artifact tier

        The last-k turns are appended on top of this, untouched, by the caller —
        they are conversational continuity, not retrieved evidence, so the
        narrator neither sees nor rewrites them.
        """
        from ..utils.tokens import count_tokens
        for _k in ("selected_turn_ids", "budget_trimmed_turn_ids"):
            if _k in memory.cascade_trace:
                dose.metadata[_k] = memory.cascade_trace[_k]

        if narrated.summary.strip():
            dose.add_section("session_overview", narrated.summary.strip(),
                             count_tokens(narrated.summary))

        lines = []
        for nt in narrated.turns:
            t = self.turns.get(nt.turn_id)
            d = getattr(t, "event_date", None) if t is not None else None
            head = f"[{d}] Turn {nt.turn_id}: " if d else f"Turn {nt.turn_id}: "
            lines.append(head + nt.content.strip())
            dose.referenced_turn_ids.append(nt.turn_id)
        if lines:
            txt = "\n\n".join(lines)
            dose.add_section("referenced_turns", txt, count_tokens(txt))

        blocks = []
        for aid in narrated.artifact_ids:
            a = self.artifacts.get(aid)
            if a is None:
                continue
            body = self.protocol.render_artifact_for_context(a)
            blocks.append(f"[Artifact {aid} from Turn {a.turn_id}]\n{body}")
            dose.referenced_artifact_ids.append(aid)
        if blocks:
            txt = "\n\n".join(blocks)
            dose.add_section("referenced_artifacts", txt, count_tokens(txt))

        # Recent-k appended ON TOP, untouched. These are previously-injected
        # turns kept for conversational continuity, not retrieved evidence — the
        # narrator neither sees nor rewrites them, so "what was just said" is
        # always verbatim regardless of how the narration turned out.
        # always_include_recent_k == 0 means the caller wants NO recent-turn
        # context at all (a harness already showing the window verbatim, or a
        # test isolating retrieval). It is the off-switch for both paths --
        # otherwise narrator_recent_k silently re-adds turns the caller
        # explicitly disabled.
        recent_k = (0 if int(getattr(self.config, "always_include_recent_k", 4)) == 0
                    else int(getattr(self.config, "narrator_recent_k", 3)))
        if recent_k > 0 and self.turns:
            shown = set(dose.referenced_turn_ids)
            rl = []
            for tid in sorted(self.turns)[-recent_k:]:
                if tid in shown:
                    continue
                t = self.turns[tid]
                d = getattr(t, "event_date", None)
                head = f"[{d}] Turn {tid}: " if d else f"Turn {tid}: "
                rl.append(head + (t.user_query or "").strip())
                dose.referenced_turn_ids.append(tid)
            if rl:
                txt = "\n\n".join(rl)
                dose.add_section("recent_context", txt, count_tokens(txt))

        dose.metadata["narrated"] = True
        return dose

    def _memory_to_dose(self, memory, query: str = "") -> Dose:
        """Render a cascade Memory into the stable Dose surface.

        ``query`` is needed by the narrator, which composes the dose against
        the question actually being asked."""
        from ..utils.tokens import count_tokens
        dose = Dose()
        dose.metadata["memory"] = memory
        dose.metadata["used_memory"] = memory.used_memory
        dose.metadata["cascade_trace"] = memory.cascade_trace
        dose.metadata["route_trace"] = memory.route_trace
        if memory.is_empty():
            return dose  # nothing injected

        # NARRATOR (config.use_narrator): one call composes the whole dose against
        # a token contract, replacing the fixed budget_allocation split and the
        # greedy tail-cut below. Falls through to the deterministic path when it
        # is off or could not produce a valid dose — never silently, see narrator.py.
        narrated = None
        if getattr(self.config, "use_narrator", False):
            from ..operations.retrieval.narrator import run_narrator
            narrated = run_narrator(query, memory, self)
        if narrated is not None:
            return self._narrated_dose(dose, memory, narrated)

        self._budget_trim(memory)
        # Promote the selected/trimmed split onto the dose so callers can attribute
        # a missing piece of evidence without re-deriving the cascade (see
        # _budget_trim). cascade_trace is the same object, but metadata is the
        # documented surface eval harnesses read.
        for _k in ("selected_turn_ids", "budget_trimmed_turn_ids"):
            if _k in memory.cascade_trace:
                dose.metadata[_k] = memory.cascade_trace[_k]

        def _dated(content: str, turn_id) -> str:
            """Prefix the turn's narrative date (if known) so temporal answers stay
            grounded — the renderer owns this anchor, not the paraphrasing summarizer."""
            t = self.turns.get(turn_id) if turn_id is not None else None
            d = getattr(t, "event_date", None) if t is not None else None
            if d and not content.lstrip().startswith(f"[{d}]"):
                return f"[{d}] {content}"
            return content

        turn_lines, artifact_blocks, recent_lines = [], [], []
        for item in memory.items:
            if item.kind == "artifact_fragment":
                artifact_blocks.append(
                    f"[Artifact {item.source_artifact_id} from Turn {item.source_turn_id}]\n"
                    f"{item.content}")
                if item.source_turn_id is not None:
                    dose.referenced_artifact_ids.append(item.source_artifact_id)
            elif item.kind == "recent":
                recent_lines.append(_dated(item.content, item.source_turn_id))
                if item.source_turn_id is not None:
                    dose.referenced_turn_ids.append(item.source_turn_id)
            else:  # "turn"
                turn_lines.append(_dated(item.content, item.source_turn_id))
                if item.source_turn_id is not None:
                    dose.referenced_turn_ids.append(item.source_turn_id)

        if turn_lines:
            txt = "\n\n".join(turn_lines)
            dose.add_section("referenced_turns", txt, count_tokens(txt))
        if artifact_blocks:
            txt = "\n\n".join(artifact_blocks)
            dose.add_section("referenced_artifacts", txt, count_tokens(txt))
        if recent_lines:
            txt = "\n\n".join(recent_lines)
            dose.add_section("recent_context", txt, count_tokens(txt))
        dose.referenced_turn_ids = list(dict.fromkeys(dose.referenced_turn_ids))
        dose.referenced_artifact_ids = list(dict.fromkeys(dose.referenced_artifact_ids))
        return dose

    # ------------------------------------------------------------------ #
    # draw() projections: one retrieved Memory, re-shaped three ways.
    # ------------------------------------------------------------------ #
    def _referenced_turn_ids(self, memory) -> List[int]:
        """Ordered, de-duplicated source turn ids backing a Memory (turns first,
        then recent), skipping artifact fragments and unknown ids."""
        ids: List[int] = []
        for item in memory.items:
            if item.kind == "artifact_fragment":
                continue
            tid = item.source_turn_id
            if tid is not None and tid in self.turns:
                ids.append(tid)
        return list(dict.fromkeys(ids))

    def draw_user_history(self, user_query: str):
        """Projection 1 — purely past USER queries, LLM-reconstructed.

        Pulls the verbatim user utterance from each referenced turn (never any
        assistant/tool text), then asks the LLM to reconstruct a condensed,
        rephrased history of what the user has been exploring."""
        from ..observability import span, safe_call
        from ..schemas import UserHistory, UserQueryItem

        with span("draw_user_history", op_id=self._new_op_id(),
                  query=user_query[:200]) as sp:
            memory = self._draw_memory(user_query)
            queries: List[UserQueryItem] = []
            for tid in self._referenced_turn_ids(memory):
                turn = self.turns.get(tid)
                if turn is None:
                    continue
                text = self._user_text(turn)
                if not text:
                    continue
                queries.append(UserQueryItem(
                    turn_id=tid, event_date=turn.event_date, text=text))

            if not queries:
                sp.set(n_queries=0)
                return UserHistory(queries=[], summary="")

            joined = "\n".join(
                f"- [{q.event_date}] {q.text}" if q.event_date else f"- {q.text}"
                for q in queries)
            prompt = (
                "Below are a user's past questions/utterances, oldest first. Write a "
                "concise reconstruction of what this user has been asking about and "
                "exploring — a rephrased history of their intent. Do NOT invent facts "
                "or mention any assistant answers; only the user's side.\n\n"
                f"{joined}"
            )
            fallback = UserHistory(queries=queries,
                                   summary=" ".join(q.text for q in queries))
            result = safe_call(self.llm.generate_structured, prompt, UserHistory,
                               max_tokens=512, fallback=fallback,
                               name="draw_user_history.rephrase")
            # Trust the model's prose summary, but keep OUR grounded query list
            # (the model must not drop/rewrite provenance).
            result.queries = queries
            sp.set(n_queries=len(queries))
            return result

    def draw_summary(self, user_query: str):
        """Projection 2 — one plain-text summary compressing all three layers
        (user + assistant + tool) of the drawn memory."""
        from ..observability import span, safe_call
        from ..schemas import DrawSummary

        with span("draw_summary", op_id=self._new_op_id(),
                  query=user_query[:200]) as sp:
            memory = self._draw_memory(user_query)
            dose = self._memory_to_dose(memory, user_query)
            covered = list(dose.referenced_turn_ids)
            body = dose.to_string(view="chat").strip()
            if not body:
                sp.set(covered_turns=0)
                return DrawSummary(text="", covered_turn_ids=[])
            prompt = (
                "Summarize the following assembled memory into a single concise "
                "plain-text paragraph. Cover the user's asks, the assistant's answers, "
                "and any tool outputs — only what matters for continuity.\n\n"
                f"{body}"
            )
            text = safe_call(self.llm.generate, prompt, max_tokens=384,
                             fallback=body, name="draw_summary.generate")
            text = text.strip() if isinstance(text, str) else body
            sp.set(covered_turns=len(covered))
            return DrawSummary(text=text, covered_turn_ids=covered)

    def draw_roles(self, user_query: str):
        """Projection 3 — faithful OpenAI-role reconstruction (NO condensation).

        Reconstructs the drawn memory as user/assistant/tool messages, preferring
        the source-of-truth Message list on each turn and falling back to the
        derived fields for legacy positional injects."""
        from ..observability import span
        from ..schemas import RoleMessage, RoleTranscript

        with span("draw_roles", op_id=self._new_op_id(),
                  query=user_query[:200]) as sp:
            memory = self._draw_memory(user_query)
            msgs: List[RoleMessage] = []
            for tid in self._referenced_turn_ids(memory):
                turn = self.turns.get(tid)
                if turn is None:
                    continue
                if turn.messages:
                    for m in turn.messages:
                        role = getattr(m, "role", "user")
                        if role == "system":
                            continue  # session metadata, not exchange content
                        content = (getattr(m, "content", "") or "").strip()
                        if not content:
                            continue
                        msgs.append(RoleMessage(role=role, content=content,
                                                source_turn_id=tid))
                else:
                    # Legacy positional inject(): rebuild from derived fields.
                    uq = (turn.user_query or "").strip()
                    if uq:
                        msgs.append(RoleMessage(role="user", content=uq, source_turn_id=tid))
                    for tc in turn.tool_calls:
                        out = (tc.result_summary or "").strip()
                        if out:
                            msgs.append(RoleMessage(role="tool", content=out, source_turn_id=tid))
                    resp = (turn.agent_response or "").strip()
                    if resp:
                        msgs.append(RoleMessage(role="assistant", content=resp, source_turn_id=tid))
            sp.set(n_messages=len(msgs))
            return RoleTranscript(messages=msgs)

    @staticmethod
    def _user_text(turn) -> str:
        """The user's verbatim utterance for a turn (Message path preferred,
        derived user_query as fallback). Never assistant/tool content."""
        if turn.messages:
            for m in turn.messages:
                if getattr(m, "role", None) == "user":
                    c = (getattr(m, "content", "") or "").strip()
                    if c:
                        return c
        return (turn.user_query or "").strip()

    def inject(
        self,
        user_query: str,
        tool_calls: Optional[List[ToolCallRecord]] = None,
        agent_response: str = "",
        tool_outputs: Optional[List[Any]] = None,
    ) -> TurnNode:
        """Ingest a completed turn (LEGACY positional shape).

        Back-compat shim: kept so every existing adapter/test keeps working. New
        code should prefer ``inject_messages`` (the open message-list path). This
        builds the same TurnNode via the shared ``_ingest_exchange`` core."""
        return self._ingest_exchange(
            user_query=user_query,
            tool_calls=tool_calls or [],
            agent_response=agent_response,
            tool_outputs=tool_outputs,
            messages=None,
        )

    def inject_messages(self, messages: "list") -> TurnNode:
        """Ingest ONE exchange given as a message list (the primary path).

        ``messages`` is a list of ``Message`` (or OpenAI-shape dicts) forming one
        exchange (user -> chained assistant/tool steps -> final assistant). Artifact
        tier activates iff a ``tool`` message is present (schema-driven). System
        messages, if any, are stored as session metadata and excluded from memory."""
        from .messages import (coerce_message, extract_system_messages,
                               exchange_user_text, exchange_final_response,
                               exchange_tool_messages, exchange_tool_calls)
        exchange = [coerce_message(m) for m in messages]
        for sysm in extract_system_messages(exchange):
            self.system_messages.append(sysm)
        exchange = [m for m in exchange if m.role != "system"]
        if not exchange:
            raise ValueError("inject_messages: exchange has no non-system messages")

        user_query = exchange_user_text(exchange)
        agent_response = exchange_final_response(exchange)
        # Build ToolCallRecords + paired raw outputs from the exchange's tool msgs
        # (schema-driven activation: only tool messages yield artifacts).
        tool_msgs = exchange_tool_messages(exchange)
        raw_calls = exchange_tool_calls(exchange)
        tool_calls: List[ToolCallRecord] = []
        tool_outputs: List[Any] = []
        for i, tm in enumerate(tool_msgs):
            name = tm.name or (_call_name(raw_calls[i]) if i < len(raw_calls) else "tool")
            params = _call_args(raw_calls[i]) if i < len(raw_calls) else {}
            tool_calls.append(ToolCallRecord(tool_name=name, parameters=params))
            # prefer a raw output object (metadata) over the text content
            tool_outputs.append(tm.metadata.get("raw_output", tm.content))

        return self._ingest_exchange(
            user_query=user_query, tool_calls=tool_calls,
            agent_response=agent_response, tool_outputs=tool_outputs or None,
            messages=exchange,
        )

    def observe(self, message: "object") -> Optional[TurnNode]:
        """Streaming ingestion: buffer messages, flush a TurnNode when the next
        ``user`` message starts a new exchange. Returns the flushed TurnNode (the
        PREVIOUS exchange) or None while still buffering. Call ``flush()`` at end."""
        from .messages import coerce_message
        m = coerce_message(message)
        if m.role == "system":
            self.system_messages.append(m)
            return None
        flushed = None
        if m.role == "user" and self._observe_buffer:
            flushed = self.inject_messages(self._observe_buffer)
            self._observe_buffer = []
        self._observe_buffer.append(m)
        return flushed

    def flush(self) -> Optional[TurnNode]:
        """Flush any buffered ``observe`` messages as a final exchange."""
        if self._observe_buffer:
            turn = self.inject_messages(self._observe_buffer)
            self._observe_buffer = []
            return turn
        return None

    def _ingest_exchange(
        self,
        user_query: str,
        tool_calls: List[ToolCallRecord],
        agent_response: str,
        tool_outputs: Optional[List[Any]],
        messages: "Optional[list]",
    ) -> TurnNode:
        """Shared ingestion core for both inject() and inject_messages(). Identical
        behavior to the original inject() — this is the single source of truth."""
        from ..observability import span, safe_call
        with span("ingest", op_id=self._new_op_id(),
                  query=user_query[:200]) as _ingest_sp:
            return self._ingest_exchange_traced(
                user_query, tool_calls, agent_response, tool_outputs, messages,
                _ingest_sp)

    def _ingest_exchange_traced(
        self,
        user_query: str,
        tool_calls: List[ToolCallRecord],
        agent_response: str,
        tool_outputs: Optional[List[Any]],
        messages: "Optional[list]",
        _sp,
    ) -> TurnNode:
        from ..observability import safe_call
        turn_id = self._next_turn_id()

        # Clustering v4: Stage A — one LLM call does assignment + ellipsis-resolution
        # + NER on the raw turn with global cluster visibility. We embed the RESOLVED
        # text (self-contained) so short/elliptical turns stop polluting the geometry.
        # Resource grounding (cross-domain): named handles this turn works against
        # (db/table/api/file/task). Lets Stage A rejoin a cluster when a turn re-enters
        # a prior working context after an interleaving gap. Empty for conversation.
        resources = safe_call(self.protocol.extract_resources, user_query, tool_calls,
                              fallback=[], name="protocol.extract_resources") or []
        # Compact rendering of the full exchange, fed to Stage A so its single LLM
        # call also writes the turn summary (folds away the separate summarizer
        # call). Only built when LLM summaries are on — the extractive path
        # doesn't need it.
        # Built unconditionally. It was gated on generate_summaries, but Stage A
        # also reads it for ENTITY extraction -- and the response is where
        # alternate names enter ("explorer 22 ... also called BE-B or Beacon
        # Explorer-B"). Under generate_summaries=False, Stage A saw "(none)" for
        # the exchange and silently lost every response-side term, so a cost
        # setting quietly degraded retrieval. Building the string is free.
        if messages:
            from .messages import render_exchange
            exchange_body = render_exchange(messages, max_chars=600,
                                            include_tool_output=True)
        else:
            lines = [f"Utterance: {user_query}"]
            # result_summary may not be filled yet at this point (that happens
            # after artifact storage) — fall back to the call parameters.
            tools = ", ".join(
                f"{tc.tool_name}({tc.result_summary or tc.parameters})"
                for tc in tool_calls)
            if tools:
                lines.append(f"Tools used: {tools}")
            if (agent_response or "").strip():
                lines.append(f"Response: {agent_response.strip()[:300]}")
            exchange_body = "\n".join(lines)
        # The turn's narrative date, read BEFORE Stage A so relative time
        # expressions can be resolved to absolute dates at ingest. Measured on the
        # LoCoMo holdout: "When did Caroline go to the support group?" retrieved
        # the right turn ("...support group yesterday", dated 8 May) and still
        # answered "Not specified" -- the answer needed 8 May minus one day, and
        # the agent never does that arithmetic. Resolving it here fixes the whole
        # temporal category without touching the agent.
        _event_date = None
        for _m in (messages or []):
            _d = (getattr(_m, "metadata", None) or {}).get("event_date")
            if _d:
                _event_date = _d
                break
        resolved_text, stage_a_entities, cluster_id, stage_a_summary = \
            self._assign_cluster_v4(user_query, resources, exchange_body,
                                    event_date=_event_date)
        query_embedding = self.embedding_model.embed(resolved_text)

        artifact_ids = self._store_artifacts(turn_id, tool_calls, tool_outputs)

        for tc in tool_calls:
            if not tc.result_summary:
                tc.result_summary = self.protocol.summarize_tool_call(tc)

        # Prefer Stage A's summary (same call, zero extra cost); fall back to the
        # dedicated summarizer only when Stage A didn't produce one (cosine-
        # fallback path, stub LLMs, or a declining model).
        turn_summary = stage_a_summary if (
            self.config.generate_summaries and stage_a_summary
        ) else self._generate_turn_summary(user_query, tool_calls,
                                           agent_response, messages)
        # Cap BOTH producers. Stage A writes this summary inline as one of four
        # outputs, so it ignores length instructions more often than the dedicated
        # summariser does — and every cluster summary is built from these.
        from ..operations.summarization import _cap_tokens
        turn_summary = _cap_tokens(
            turn_summary, int(getattr(self.config, "turn_summary_max_tokens", 40)))
        turn = TurnNode(
            turn_id=turn_id,
            user_query=user_query,
            resolved_text=resolved_text,
            user_query_embedding=query_embedding,
            tool_calls=tool_calls,
            artifact_ids=artifact_ids,
            agent_response=agent_response,
            turn_summary=turn_summary,
            cluster_id=cluster_id,
            resources=resources,
            token_count=count_tokens(user_query + agent_response),
        )
        turn.messages = messages  # source-of-truth exchange (None for legacy path)
        # Event/narrative date: read from the first message's metadata when supplied
        # (e.g. LoCoMo session timestamp). Rendered inline at draw time so temporal
        # questions stay grounded regardless of how Stage A / summaries reword the turn.
        if messages:
            for _m in messages:
                _meta = getattr(_m, "metadata", None) or {}
                _d = _meta.get("event_date")
                if _d:
                    turn.event_date = _d
                    break

        # Per-turn metadata (Win 3): v4 folds NER into Stage A — entities come from the
        # LLM on RESOLVED text (no regex greeting noise like "Hey Mel"/"Good"). We still
        # build a multi-vector KEY embedding = embed(resolved + entities + keyphrases) so
        # entity matches get a retrieval pathway beyond the raw query.
        # Sub-turn facts (mid-turn cross-reference fix, opt-in): one extra LLM call
        # (light tier) pulls atomic, self-contained claims out of the turn BEFORE the
        # enriched key is built, so a claim buried under an unrelated dominant topic
        # gets its own text in the index (Run 3) even without the fact-edge (Run 4).
        # IMPORTANT (F15): extract from the FULL exchange (resolved user text +
        # agent response), NOT just resolved_text. A weak back-reference often lives
        # in the ASSISTANT's message ("...using the same mechanism that controls
        # payments"); resolved_text is user-derived and drops it, so the connecting
        # fact never gets extracted. resolved_text keeps the user-side ellipsis
        # resolution; agent_response contributes the assistant-side content.
        if getattr(self.config, "extract_facts_llm", False):
            from ..operations.metadata import LLMFactExtractor
            max_facts = getattr(self.config, "max_facts_per_turn", 4)
            extractor = LLMFactExtractor(self.summary_llm, max_facts=max_facts)
            fact_source = resolved_text
            if agent_response:
                fact_source = f"{resolved_text}\n{agent_response}"
            turn.facts = extractor.extract(fact_source)
            if getattr(self.config, "use_fact_links", False) and turn.facts:
                turn.fact_embeddings = [
                    safe_call(self.embedding_model.embed, f, fallback=None,
                             name="embedding_model.embed(fact)")
                    for f in turn.facts
                ]
                turn.fact_embeddings = [e for e in turn.fact_embeddings if e is not None] or None

        if getattr(self.config, "extract_metadata", True):
            from ..operations.metadata import extract_turn_metadata, build_enriched_key
            # Extract over the FULL EXCHANGE, not the user side alone. The answer
            # to a question routinely introduces the vocabulary a later query will
            # be phrased in -- alternate names, abbreviations, parent entities --
            # and none of it is in the user's turn. Observed on CORAL: a response
            # read "explorer 22 (known as s-66b pre-launch; also called be-b or
            # beacon explorer-b)", the gold passage indexes those aliases, and the
            # retrieval query carried only "Explorer 22" because NER never saw the
            # response. Recall on those turns was 0.
            #
            # This is the same defect the fact extractor already carries a fix for
            # (facts read resolved_text + agent_response); entities and keyphrases
            # were simply never given the same treatment.
            meta_source = resolved_text
            if agent_response:
                meta_source = f"{resolved_text}\n{agent_response}"
            _ents, kps = extract_turn_metadata(meta_source)
            # Stage A's NER is LLM-quality but reads the user turn only, so union
            # rather than replace: keep its precision, add the response's terms.
            turn.entities = list(dict.fromkeys(list(stage_a_entities or []) + _ents))
            turn.keyphrases = kps
            key_text = build_enriched_key(meta_source, turn.entities, kps, facts=turn.facts)
            turn.enriched_key_embedding = safe_call(
                self.embedding_model.embed, key_text, fallback=None,
                name="embedding_model.embed(enriched_key)")
        # extract_metadata=False is the ablation "bare turn": no entities/keyphrases/
        # enriched key (Stage A entities are part of the metadata enrichment we ablate).

        # Linked-list spine (Win 1a): point this turn back to the immediately prior
        # turn and forward-link that prior turn to this one. This linear order is
        # independent of clustering, so retrieval can always walk the real
        # conversation flow regardless of how turns scattered across clusters.
        if self.turns:
            prev_id = max(self.turns)        # most-recently ingested turn id
            turn.prev_turn_id = prev_id
            self.turns[prev_id].next_turn_id = turn_id
        self.turns[turn_id] = turn

        cluster = self.clusters[cluster_id]
        cluster.turn_ids.append(turn_id)
        # Centroid retained only for the read-path embedding fallback + optional
        # scaling pre-filter (OFF by default); v4 assignment no longer uses it.
        cluster.update_centroid(query_embedding)
        cluster.key_artifact_ids.extend(artifact_ids)
        cluster.importance_score = 1.0
        self._refresh_cluster_keywords(cluster)
        # Stage B — resummarize the affected cluster (incremental most turns; periodic
        # full re-read to fight summary drift). Self-contained by construction.
        if self.config.generate_summaries:
            self._resummarize_cluster(cluster)
        else:
            cluster.summary = self._extractive_cluster_summary(cluster)

        from ..utils.tracelog import log_step
        log_step("inject", turn_id=turn_id, cluster_id=cluster_id,
                 user_query=user_query, turn_summary=turn_summary,
                 n_clusters=len(self.clusters), n_turns=len(self.turns))

        self._wire_edges(turn_id, cluster_id, artifact_ids)
        self._wire_reference_links(turn)
        # v4: no merge/split/decay maintenance pass — clusters are self-contained.
        _sp.set(turn_id=turn_id, cluster_id=cluster_id, n_turns=len(self.turns))
        if self._recorder is not None:
            self._recorder.on_turn(turn)
        return turn

    def _wire_reference_links(self, turn: "TurnNode") -> None:
        """Inter-cluster reference links (Win 1b): connect this turn to the most
        embedding-similar PRIOR turns above a threshold (bidirectional). These links
        bridge clusters — one conversation thread scatters across clusters as its topic
        drifts, but pairwise similarity links survive that drift, so retrieval can reach
        related evidence regardless of which cluster it landed in (the N3 scatter fix;
        A-Mem's linking insight). Domain-general: same mechanism connects conversational
        entity-mentions and tool data-flow (similar tool outputs/queries)."""
        if not getattr(self.config, "use_reference_links", True):
            return
        emb = turn.user_query_embedding
        if emb is None or len(self.turns) <= 1:
            return
        m = getattr(self.config, "reference_link_m", 3)
        thr = getattr(self.config, "reference_link_threshold", 0.5)
        use_facts = getattr(self.config, "use_fact_links", False)
        fact_m = getattr(self.config, "fact_link_m", 3)
        my_ents = {e.lower() for e in turn.entities}
        scored = []       # turn-level (+ entity-overlap boost) candidates
        fact_scored = []  # FACT-LEVEL candidates — own top-M budget (F11)
        for tid, other in self.turns.items():
            if tid == turn.turn_id or other.user_query_embedding is None:
                continue
            sim = cosine_similarity(emb, other.user_query_embedding)
            # ENTITY-OVERLAP boost (Win 3 feeds Win 1b): turns naming the same entity
            # ("Caroline") are linked even if embeddings drifted — directly bridges a
            # thread that scattered by topic but shares a subject.
            shared = my_ents & {e.lower() for e in other.entities}
            if shared:
                sim = max(sim, thr)  # ensure an entity-shared pair clears the bar
            if sim >= thr:
                scored.append((sim, tid))
            # FACT-LEVEL boost (Phase 2, use_fact_links): the mid-turn cross-reference
            # fix. A buried, weakly-worded claim ("that nightly thing from before") can
            # embed close to an earlier fact ("password rotation restarts auth pods")
            # even though the two WHOLE turns don't — the dominant topic of each turn
            # drowns the connection out at turn-embedding granularity. Scored as its
            # OWN candidate pool (not folded into `sim` above) — F11 found that adding
            # fact comparisons multiplies the number of above-threshold candidates,
            # so letting them compete for the SAME reference_link_m slots as strong
            # turn-level matches silently starved the fact edge out on some runs.
            if use_facts and turn.fact_embeddings and other.fact_embeddings:
                best_fact_sim = max(
                    cosine_similarity(fe, ofe)
                    for fe in turn.fact_embeddings for ofe in other.fact_embeddings
                )
                if best_fact_sim >= thr:
                    fact_scored.append((best_fact_sim, tid))
        scored.sort(reverse=True)
        fact_scored.sort(reverse=True)
        winners = {tid for _, tid in scored[:m]} | {tid for _, tid in fact_scored[:fact_m]}
        for tid in winners:
            if tid not in turn.references:
                turn.references.append(tid)
            if turn.turn_id not in self.turns[tid].references:   # bidirectional
                self.turns[tid].references.append(turn.turn_id)

    # Backwards-friendly aliases.
    get_context = draw
    ingest = inject
    ingest_turn = inject

    def get_session_overview(self) -> str:
        clusters = sorted(self.clusters.values(), key=lambda c: c.importance_score, reverse=True)
        return "\n".join(
            f"**{c.label}** (Turns {', '.join(map(str, c.turn_ids))}): {c.summary}"
            for c in clusters
        )

    def get_turn(self, turn_id: int) -> Optional[TurnNode]:
        return self.turns.get(turn_id)

    def get_artifact(self, artifact_id: str) -> Optional[ArtifactNode]:
        return self.artifacts.get(artifact_id)

    def get_lineage(self, artifact_id: str) -> List[str]:
        """Return ancestor artifact_ids (parents, grandparents, ...)."""
        lineage: List[str] = []
        frontier = [artifact_id]
        seen = {artifact_id}
        while frontier:
            current = frontier.pop(0)
            artifact = self.artifacts.get(current)
            if not artifact or not artifact.derived_from:
                continue
            for parent in artifact.derived_from:
                if parent not in seen:
                    seen.add(parent)
                    lineage.append(parent)
                    frontier.append(parent)
        return lineage

    def export_graph(self) -> Dict[str, Any]:
        """Return a networkx-compatible node/edge dict for visualization."""
        nodes = []
        for cid, c in self.clusters.items():
            nodes.append({"id": cid, "tier": 1, "label": c.label})
        for tid, t in self.turns.items():
            nodes.append({"id": str(tid), "tier": 2, "label": t.turn_summary[:40]})
        for aid, a in self.artifacts.items():
            nodes.append({"id": aid, "tier": 3, "label": a.artifact_type.value})
        edges = [
            {"source": e.source_id, "target": e.target_id,
             "type": e.edge_type.value, "weight": e.weight}
            for e in self.edges
        ]
        return {"nodes": nodes, "edges": edges}

    # ------------------------------------------------------------------ #
    # Ingestion helpers
    # ------------------------------------------------------------------ #

    def _next_turn_id(self) -> int:
        tid = self._turn_counter
        self._turn_counter += 1
        return tid

    def _store_artifacts(self, turn_id, tool_calls, tool_outputs) -> List[str]:
        artifact_ids: List[str] = []
        if not tool_outputs:
            return artifact_ids
        for i, tc in enumerate(tool_calls):
            raw_output = tool_outputs[i] if i < len(tool_outputs) else None
            if raw_output is None:
                continue
            artifact = self.protocol.extract_artifact(
                tool_name=tc.tool_name,
                tool_params=tc.parameters,
                tool_output=raw_output,
                turn_id=turn_id,
            )
            # Derivation detection (against artifacts that already exist).
            # Ablation: w/o lineage -> skip derived-from tracking.
            if self.config.use_lineage:
                parents = self.protocol.detect_derivation(artifact, self.artifacts)
                if parents:
                    artifact.derived_from = parents

            self.artifacts[artifact.artifact_id] = artifact
            artifact_ids.append(artifact.artifact_id)
            tc.artifact_id = artifact.artifact_id

            if artifact.derived_from:
                for parent_id in artifact.derived_from:
                    self.edges.append(Edge(artifact.artifact_id, parent_id,
                                           EdgeType.ARTIFACT_DERIVED_FROM))
        return artifact_ids

    def _generate_turn_summary(self, user_query, tool_calls, agent_response,
                               messages=None) -> str:
        if self.config.generate_summaries:
            return self.summarizer.turn_summary(user_query, tool_calls,
                                                agent_response, messages)
        # extractive fallback (no LLM): render the exchange if present, else fields
        if messages:
            from .messages import render_exchange
            return render_exchange(messages, max_chars=300)
        tools = "; ".join(tc.result_summary or tc.tool_name for tc in tool_calls)
        base = user_query
        if tools:
            base += f" | tools: {tools}"
        if agent_response:
            base += f" | {agent_response[:120]}"
        return base[:300]

    def _extractive_cluster_summary(self, cluster: TopicCluster) -> str:
        turn_summaries = [self.turns[tid].turn_summary for tid in cluster.turn_ids if tid in self.turns]
        return " ".join(turn_summaries)[:600]

    def _wire_edges(self, turn_id, cluster_id, artifact_ids):
        # Structural edges only. v3 retrieval is decided at draw() time by the
        # cascade, so we no longer precompute reference edges at ingest. (Lineage
        # / ARTIFACT_DERIVED_FROM edges are created in _store_artifacts.)
        self.edges.append(Edge(cluster_id, str(turn_id), EdgeType.CLUSTER_CONTAINS_TURN))
        for aid in artifact_ids:
            self.edges.append(Edge(str(turn_id), aid, EdgeType.TURN_PRODUCED_ARTIFACT))

    # ------------------------------------------------------------------ #
    # Clustering
    # ------------------------------------------------------------------ #

    def _assign_cluster_v4(self, user_query: str, resources: "Optional[list]" = None,
                           exchange_body: "Optional[str]" = None,
                           event_date: "Optional[str]" = None):
        """Clustering v4 write-path: Stage A (assign + resolve + NER + turn summary)
        in one LLM call.

        Returns (resolved_text, entities, cluster_id, summary). Robust to topic
        drift, elliptical/near-empty turns. No centroid geometry in the decision —
        the LLM reasons over all cluster summaries + the previous-k turns with
        global visibility, so clusters stay self-contained (no merge/split needed).
        ``summary`` is Stage A's 1-2 sentence exchange summary ("" when Stage A
        didn't run or declined — callers fall back to the summarizer)."""
        # Ablation: w/o clustering -> a single flat bucket holds every turn. Still run
        # Stage A so resolved_text/entities are populated for retrieval.
        if not self.config.use_clustering:
            from ..operations.retrieval.cluster_assign_v4 import stage_a
            dec = stage_a(user_query, self, resources=resources,
                          exchange_body=exchange_body, event_date=event_date)
            if not self.clusters:
                cid = self._create_new_cluster(user_query)
                self.clusters[cid].label = "Session"
            else:
                cid = next(iter(self.clusters))
            return dec.resolved_text, dec.entities, cid, dec.summary

        # v4 Stage A (the default). Cosine fallback only when LLM assignment is off.
        if self.config.llm_cluster_assignment:
            from ..operations.retrieval.cluster_assign_v4 import stage_a
            dec = stage_a(user_query, self, resources=resources,
                          exchange_body=exchange_body, event_date=event_date)
            if dec.decision == "new":
                cid = self._create_new_cluster(user_query)
            else:
                cid = dec.decision  # already hallucination-guarded in stage_a
            return dec.resolved_text, dec.entities, cid, dec.summary

        # Fallback: cosine-threshold assignment (offline / ablation). Resolution/NER
        # are unavailable here, so resolved_text == user_query and entities == [].
        embedding = self.embedding_model.embed(user_query)
        if not self.clusters:
            return user_query, [], self._create_new_cluster(user_query), ""
        best_cluster_id, best_similarity = None, -1.0
        for cluster_id, cluster in self.clusters.items():
            if cluster.centroid is not None:
                sim = cosine_similarity(embedding, cluster.centroid)
                if sim > best_similarity:
                    best_similarity, best_cluster_id = sim, cluster_id
        if best_similarity >= self.config.cluster_threshold and best_cluster_id is not None:
            return user_query, [], best_cluster_id, ""
        return user_query, [], self._create_new_cluster(user_query), ""

    def _create_new_cluster(self, user_query: str) -> str:
        cluster_id = f"cluster_{len(self.clusters)}"
        while cluster_id in self.clusters:   # ensure uniqueness
            cluster_id += "_"
        self.clusters[cluster_id] = TopicCluster(
            cluster_id=cluster_id,
            label=self.summarizer.cluster_label(user_query),
            turn_count=0,
            importance_score=1.0,
        )
        return cluster_id

    def _resummarize_cluster(self, cluster: TopicCluster) -> None:
        """Clustering v4 Stage B: keep the cluster summary a tight, faithful description.

        Incremental update most turns (old summary + the new resolved turn); periodic
        FULL re-read from all member turns every ``resummary_full_interval`` turns and
        at size boundaries, to fight the summary drift that made v3 summaries balloon
        into generic catch-alls (the root cause of cluster collapse)."""
        n = len(cluster.turn_ids)
        # Singleton cluster: the turn's own summary IS the cluster summary — an
        # LLM "summarize this one summary" call adds nothing but cost and
        # paraphrase drift. Most clusters start life here.
        if n == 1:
            t = self.turns.get(cluster.turn_ids[0])
            if t is not None:
                cluster.summary = t.turn_summary or t.resolved_text or t.user_query
                return
        boundaries = set(getattr(self.config, "resummary_full_boundaries", (15, 30, 50)))
        interval = getattr(self.config, "resummary_full_interval", 8)
        do_full = (not cluster.summary) or (n in boundaries) or (interval and n % interval == 0)
        if do_full:
            turns = [self.turns[t] for t in cluster.turn_ids if t in self.turns]
            cluster.summary = self.summarizer.regenerate_cluster_summary(cluster, turns)
        else:
            last_id = cluster.turn_ids[-1]
            last_turn = self.turns.get(last_id)
            if last_turn is not None:
                cluster.summary = self.summarizer.update_cluster_summary(cluster, last_turn)



    # ------------------------------------------------------------------ #
    # Serialization
    # ------------------------------------------------------------------ #

    def serialize(self) -> Dict[str, Any]:
        from ..utils.serialization import serialize_state
        return serialize_state(self)

    @classmethod
    def deserialize(
        cls,
        state: Dict[str, Any],
        protocol: Protocol,
        embedding_model: EmbeddingModel,
        config: Optional[SyringeConfig] = None,
        llm: Optional[LLMInterface] = None,
    ) -> "Syringe":
        from ..utils.serialization import deserialize_state
        return deserialize_state(cls, state, protocol, embedding_model, config, llm)


# --------------------------------------------------------------------------- #
# Module helpers (OpenAI-shape tool_call parsing) — kept at module scope so they
# don't split the Syringe class body.
# --------------------------------------------------------------------------- #

def _call_name(tc: Any) -> str:
    """Extract a tool name from an OpenAI-shape tool_call dict (or object)."""
    if isinstance(tc, dict):
        return tc.get("name") or (tc.get("function") or {}).get("name") or "tool"
    return getattr(tc, "name", "tool")


def _call_args(tc: Any) -> Dict[str, Any]:
    """Extract tool arguments from an OpenAI-shape tool_call dict (or object)."""
    if isinstance(tc, dict):
        args = tc.get("arguments")
        if args is None:
            args = (tc.get("function") or {}).get("arguments")
        if isinstance(args, dict):
            return args
        if isinstance(args, str):
            try:
                import json
                return json.loads(args)
            except Exception:
                return {"_raw": args}
        return {}
    return {}
