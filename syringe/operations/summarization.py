"""LLM-backed summary generation for turns and clusters."""
from __future__ import annotations

import re
from typing import List

from ..core.config import SyringeConfig
from ..core.types import ToolCallRecord, TopicCluster, TurnNode
from ..llm.base import LLMInterface

_STOPWORDS = {"the", "a", "an", "of", "to", "and", "for", "with", "me", "show",
              "please", "from", "this", "that", "now", "load", "get"}


def _cap_tokens(text: str, cap: int) -> str:
    """Trim to ``cap`` tokens, budgeting for the ellipsis so the FINAL string
    honours the cap. Prompt length instructions are a request, not a guarantee,
    and these summaries are re-read on every draw."""
    from ..utils.tokens import count_tokens
    text = (text or "").strip()
    if not text or count_tokens(text) <= cap:
        return text
    kept = []
    for w in text.split():
        kept.append(w)
        if count_tokens(" ".join(kept).rstrip(" ,;:") + "…") > cap:
            kept.pop()
            break
    return (" ".join(kept).rstrip(" ,;:") + "…") if kept else text


class Summarizer:
    def __init__(self, llm: LLMInterface, config: SyringeConfig):
        self.llm = llm
        self.config = config

    def turn_summary(self, user_query: str, tool_calls: List[ToolCallRecord],
                     agent_response: str, messages=None) -> str:
        # Message path (preferred): render the whole exchange — handles chained
        # tool calls / multiple assistant steps richly, via the single renderer.
        if messages:
            from ..core.messages import render_exchange
            body = render_exchange(messages, max_chars=600, include_tool_output=True)
        else:
            # Legacy path: build the prompt from ONLY the fields that exist.
            # Tool-agent turns have tools+response; conversational turns have
            # neither — including empty "Tools used:"/"Response:" lines makes the
            # LLM reply "please provide the content...", poisoning the router/gate
            # that read this summary. Conditional scaffolding keeps it task-agnostic.
            tools = ", ".join(f"{tc.tool_name}({tc.result_summary})" for tc in tool_calls)
            resp = (agent_response or "").strip()
            lines = [f"Utterance: {user_query}"]
            if tools:
                lines.append(f"Tools used: {tools}")
            if resp:
                lines.append(f"Response: {resp[:300]}")
            body = "\n".join(lines)
        # A turn summary now has ONE consumer: the cluster summariser, which needs
        # to know what a turn was ABOUT. The turn's own text reaches the agent
        # verbatim (config.verbatim_turn_evidence), so restating its content here
        # buys nothing and inflates every cluster summary built from it.
        cap = int(getattr(self.config, "turn_summary_max_tokens", 40))
        prompt = (
            "In ONE short sentence, say what this interaction was about. "
            "Do not restate its content, list results, or reproduce values — the "
            "turn's own text is kept verbatim elsewhere. "
            "PRESERVE any time expressions exactly as stated — both absolute dates "
            "AND relative ones like 'yesterday', 'last week', 'two years ago', "
            "'this morning'. Never drop or generalize a time reference (e.g. keep "
            "'went yesterday', do not rewrite it as 'went'); downstream answers "
            "resolve these against the turn's date. "
            "Write the summary directly; do not ask for more content.\n\n"
            f"{body}\n\nOne-sentence summary:"
        )
        out = (self.llm.generate(prompt, max_tokens=max(48, cap + 16)) or "").strip()
        # Last-resort guard: if the model still degenerates into a meta-reply,
        # fall back to the raw utterance (always better than "please provide...").
        low = out.lower()
        if not out or "provide the content" in low or low.startswith("please provide"):
            return user_query[:200]
        return _cap_tokens(out, cap)

    # Structured Stage B (cluster summaries): the LLM fills a schema (topic /
    # state / entities / key_data / open_threads) which we render to one compact
    # paragraph. Free-prose summaries drifted into meta-commentary ("no concrete
    # data references were provided, so there is nothing to summarize") and led
    # with error minutiae instead of thread state — the router routes on these,
    # so that noise directly costs recall.
    # A cluster summary exists for ONE job: letting the router decide whether a
    # thread is ABOUT the incoming query. It is not a record of what the thread
    # produced — the turns hold that, and they are fetched afterwards. The
    # previous rules asked for verbatim values in key_data, which grew summaries
    # without bound and turned routing into substring matching against an
    # inventory of past results.
    _CLUSTER_RULES = (
        "Write a HIGH-LEVEL topic description, in plain words, as if telling a "
        "colleague what this thread is about.\n"
        "- Say what the user is trying to find out or do, and name the tables / "
        "people / systems involved.\n"
        "- Do NOT include result rows, counts, IDs, dates, or any quoted output. "
        "Do NOT list what each turn said.\n"
        "- NAME EVERY DISTINCT SUB-TOPIC the thread covers, even minor ones. This "
        "is the ONLY description the router sees when deciding whether a future "
        "question belongs here: a sub-topic you leave out is unreachable. If the "
        "thread covers support groups, pottery, camping and adoption, say all "
        "four -- do not generalize them into 'personal life'. Prefer a list of "
        "concrete sub-topics over an elegant abstraction.\n"
        "- Two to four sentences. Someone reading only this must be able to tell "
        "whether a new question belongs to this thread.\n"
        "- Leave a field EMPTY if it does not apply — never write that information "
        "is absent or missing."
    )

    _EXAMPLE = (
        "Example of the right level of detail:\n"
        "  \"Identifying semesters with zero student enrolments using a LEFT JOIN "
        "between the Semesters and Student_Enrolment tables, and reporting the "
        "enrolment-free terms with their IDs and names.\"\n"
        "Example of the WRONG level (never do this): restating each turn, or "
        "listing the rows/values the queries returned."
    )

    def _max_words(self) -> int:
        """The cap expressed to the MODEL. The truncator counts tokens, but a
        prompt that says "N tokens" asks the model to budget in a unit it
        cannot count; words it can. ~1.33 tokens/word for English prose."""
        return int(self._max_tokens() / 1.33)

    def _max_tokens(self) -> int:
        # Hard ceiling on the summary itself, independent of the structured-call
        # budget: the router reads every cluster summary on every draw, so their
        # combined length is a per-draw prompt cost paid N times.
        return int(getattr(self.config, "cluster_summary_max_tokens", 150))

    def update_cluster_summary(self, cluster: TopicCluster, new_turn: TurnNode) -> str:
        prompt = (
            f"Update this topic-thread summary to account for the new interaction.\n"
            f"{self._CLUSTER_RULES}\n{self._EXAMPLE}\n\n"
            f"Current summary: {cluster.summary or '(no previous summary)'}\n"
            f"New turn (Turn {new_turn.turn_id}): {new_turn.turn_summary}\n\n"
            f"Keep the updated summary under {self._max_words()} words. If the new "
            f"turn does not change what the thread is ABOUT, return the current "
            f"summary essentially unchanged rather than appending to it."
        )
        return self._structured_cluster_summary(prompt, fallback=cluster.summary or "")

    def regenerate_cluster_summary(self, cluster: TopicCluster, turns: List[TurnNode]) -> str:
        joined = "\n".join(f"Turn {t.turn_id}: {t.turn_summary}" for t in turns)
        prompt = (
            f"Describe what this topic thread is about, from its turns.\n"
            f"{self._CLUSTER_RULES}\n{self._EXAMPLE}\n\n{joined}\n\n"
            f"Keep it under {self._max_words()} words."
        )
        return self._structured_cluster_summary(prompt, fallback=cluster.summary or "")

    def _structured_cluster_summary(self, prompt: str, fallback: str) -> str:
        """One structured call -> rendered paragraph; degrades to the previous
        summary (never a meta-reply) if the model/schema call fails.

        Over-length handling COMPRESSES rather than clips. Word-truncation cuts
        mid-sentence and, worse, drops whatever came last -- and the rules ask
        the model to enumerate sub-topics, so the tail is exactly the list of
        minor topics the router needs to find them. Losing it recreates the bug
        this cap exists to avoid. Instead the model is asked to rewrite the
        summary shorter, keeping every sub-topic; clipping remains only as a
        final backstop if that rewrite also overruns.
        """
        from ..schemas import ClusterSummary
        from ..utils.tokens import count_tokens
        style = getattr(self.config, "cluster_summary_style", "topical")
        cap = self._max_tokens()

        def _gen(p):
            out = self.llm.generate_structured(
                # Generation budget must exceed the post-hoc cap, or the model is
                # cut off mid-summary and never gets to finish. +25% headroom for
                # the schema scaffolding around the prose.
                p, ClusterSummary, max_tokens=int(cap * 1.25) + 128)
            return out.render(style=style).strip()

        try:
            rendered = _gen(prompt)
            if not rendered:
                return fallback
            if count_tokens(rendered) > cap:
                shorter = _gen(
                    f"Rewrite this topic-thread summary to under "
                    f"{self._max_words()} words.\n"
                    f"KEEP EVERY DISTINCT SUB-TOPIC IT NAMES — drop adjectives, "
                    f"examples and connective prose instead. A sub-topic you "
                    f"remove becomes unreachable to the router. Do not truncate "
                    f"mid-thought; return a complete, self-contained "
                    f"description.\n\n{rendered}")
                if shorter and count_tokens(shorter) <= cap:
                    return shorter
                rendered = shorter or rendered
        except Exception:
            return fallback

        # Backstop only: the compression call failed or still overran.
        if count_tokens(rendered) > cap:
            kept = []
            for w in rendered.split():
                kept.append(w)
                if count_tokens(" ".join(kept).rstrip(" ,;:") + "…") > cap:
                    kept.pop()
                    break
            rendered = (" ".join(kept).rstrip(" ,;:") + "…") if kept else rendered
        return rendered

    def cluster_label(self, text: str) -> str:
        """Cheap 2-5 word label via keyword extraction (no LLM call needed)."""
        words = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text.lower())
        keywords = [w for w in words if w not in _STOPWORDS and len(w) > 2]
        if not keywords:
            return "Topic"
        seen = []
        for w in keywords:
            if w not in seen:
                seen.append(w)
            if len(seen) == 4:
                break
        return " ".join(w.capitalize() for w in seen)
