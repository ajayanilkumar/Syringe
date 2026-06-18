"""Context strategies to compare on ToolTurnBench.

Each strategy replays a session turn-by-turn. Before turn N's query, the harness
calls ``select(query)`` which returns a ``Selection`` (the turn_ids and
artifact_ids the strategy would put in context, plus an estimated token count).
After the turn, the harness calls ``observe(turn)`` to record it.

This lets us score *what context each method retrieves* against the gold
annotations (Context Recall / Precision) under a fixed budget.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Set

from ..core.config import SyringeConfig
from ..core.graph import Syringe
from ..core.types import ToolCallRecord
from ..embeddings.base import EmbeddingModel
from ..llm.base import LLMInterface
from ..protocols.base import Protocol
from ..utils.tokens import count_tokens
from .schema import BenchTurn, materialize


@dataclass
class Selection:
    turn_ids: Set[int] = field(default_factory=set)
    artifact_ids: Set[str] = field(default_factory=set)
    tokens: int = 0
    # "Targeted" = items selected as genuine retrieval claims, excluding the
    # always-on recency window. Used for a fairer precision (recency is
    # conversational continuity, not a retrieval decision). Falls back to the
    # full sets when a strategy doesn't distinguish them.
    targeted_turn_ids: Optional[Set[int]] = None
    targeted_artifact_ids: Optional[Set[str]] = None

    def targeted_turns(self) -> Set[int]:
        return self.turn_ids if self.targeted_turn_ids is None else self.targeted_turn_ids

    def targeted_artifacts(self) -> Set[str]:
        return self.artifact_ids if self.targeted_artifact_ids is None else self.targeted_artifact_ids


class ContextStrategy:
    """Base class. Subclasses maintain their own view of session history."""

    name = "base"
    _last_context: str = ""

    def reset(self) -> None:
        raise NotImplementedError

    def select(self, query: str) -> Selection:
        raise NotImplementedError

    def observe(self, turn: BenchTurn) -> None:
        raise NotImplementedError

    def last_context(self) -> str:
        """The context text assembled by the most recent ``select`` call.

        Used by the LLM-as-judge metrics to actually prompt a model with what
        the strategy would have surfaced."""
        return self._last_context


def _turn_text(turn: BenchTurn) -> str:
    tools = "; ".join(
        f"{tc.tool_name}({tc.parameters})" for tc in turn.tool_calls
    )
    return f"{turn.user_query}\n{tools}\n{turn.agent_response}"


def _artifact_ids(turn: BenchTurn) -> List[str]:
    return [tc.output_ref for tc in turn.tool_calls if tc.output_ref]


# --------------------------------------------------------------------------- #
# Simple baselines
# --------------------------------------------------------------------------- #

class FullContextStrategy(ContextStrategy):
    """Upper bound: keep every past turn and every artifact."""

    name = "full_context"

    def reset(self):
        self._turns: List[BenchTurn] = []

    def select(self, query: str) -> Selection:
        sel = Selection()
        toks = 0
        for t in self._turns:
            sel.turn_ids.add(t.turn_id)
            for aid in _artifact_ids(t):
                sel.artifact_ids.add(aid)
            toks += count_tokens(_turn_text(t))
        sel.tokens = toks
        self._last_context = "\n".join(_turn_text(t) for t in self._turns)
        return sel

    def observe(self, turn: BenchTurn):
        self._turns.append(turn)


class SlidingWindowStrategy(ContextStrategy):
    """Keep only the last ``k`` turns (and their artifacts)."""

    def __init__(self, k: int = 5):
        self.k = k
        self.name = f"sliding_window_k{k}"

    def reset(self):
        self._turns: List[BenchTurn] = []

    def select(self, query: str) -> Selection:
        sel = Selection()
        window = self._turns[-self.k:]
        for t in window:
            sel.turn_ids.add(t.turn_id)
            for aid in _artifact_ids(t):
                sel.artifact_ids.add(aid)
            sel.tokens += count_tokens(_turn_text(t))
        self._last_context = "\n".join(_turn_text(t) for t in window)
        return sel

    def observe(self, turn: BenchTurn):
        self._turns.append(turn)


class WindowSummaryStrategy(ContextStrategy):
    """Last ``k`` turns in full + a rolling summary of everything older.

    The summary is text-only: it preserves turn_ids it summarizes (so recall of
    *turns* can be credited) but drops artifacts (mirrors the real failure mode
    where summarization loses the actual data)."""

    def __init__(self, k: int = 5):
        self.k = k
        self.name = f"window_summary_k{k}"

    def reset(self):
        self._turns: List[BenchTurn] = []

    def select(self, query: str) -> Selection:
        sel = Selection()
        n = len(self._turns)
        recent = self._turns[-self.k:]
        older = self._turns[: max(0, n - self.k)]
        # Recent turns: full, with artifacts.
        for t in recent:
            sel.turn_ids.add(t.turn_id)
            for aid in _artifact_ids(t):
                sel.artifact_ids.add(aid)
            sel.tokens += count_tokens(_turn_text(t))
        # Older turns: summarized — turn_ids credited, artifacts lost.
        for t in older:
            sel.turn_ids.add(t.turn_id)
        summary = ""
        if older:
            summary = " ".join(t.user_query for t in older)[:2000]
            sel.tokens += count_tokens(summary)
        parts = []
        if summary:
            parts.append(f"Summary of earlier turns: {summary}")
        parts.extend(_turn_text(t) for t in recent)
        self._last_context = "\n".join(parts)
        return sel

    def observe(self, turn: BenchTurn):
        self._turns.append(turn)


# --------------------------------------------------------------------------- #
# Syringe (ours)
# --------------------------------------------------------------------------- #

class SyringeStrategy(ContextStrategy):
    """Wraps a live Syringe: draw() to select, inject() to observe."""

    name = "syringe"

    def __init__(
        self,
        protocol: Protocol,
        embedding_model: EmbeddingModel,
        config: Optional[SyringeConfig] = None,
        llm: Optional[LLMInterface] = None,
        retrieval_llm: Optional[LLMInterface] = None,
        summary_llm: Optional[LLMInterface] = None,
        reasoning_llm: Optional[LLMInterface] = None,
    ):
        self._protocol = protocol
        self._embedding_model = embedding_model
        self._config = config
        self._llm = llm
        self._retrieval_llm = retrieval_llm
        self._summary_llm = summary_llm
        self._reasoning_llm = reasoning_llm
        self.reset()

    def reset(self):
        self.sg = Syringe(
            protocol=self._protocol,
            embedding_model=self._embedding_model,
            config=self._config,
            llm=self._llm,
            retrieval_llm=self._retrieval_llm,
            summary_llm=self._summary_llm,
            reasoning_llm=self._reasoning_llm,
        )
        # Map benchmark output_ref -> the artifact_id Syringe assigned.
        self._ref_to_artifact: dict = {}
        self._bench_to_sg_turn: dict = {}

    def select(self, query: str) -> Selection:
        dose = self.sg.draw(query)
        self._last_dose = dose
        self._last_context = dose.to_string()
        sel = Selection(tokens=dose.total_tokens)
        # Translate Syringe's internal ids back to benchmark ids.
        sel.turn_ids = {
            t for t in dose.referenced_turn_ids
        }
        # Map Syringe artifact ids back to benchmark output_refs.
        inv = {v: k for k, v in self._ref_to_artifact.items()}
        sel.artifact_ids = {
            inv.get(aid, aid) for aid in dose.referenced_artifact_ids
        }
        # Targeted (non-recency) sets for a fairer precision. The legacy
        # assembler exposed a targeted/recency split via dose.metadata; the v3
        # cascade already returns only reasoned selections, so when that metadata
        # is absent we leave the targeted sets as None (-> they default to the
        # full selection in Selection.targeted_*()).
        if "targeted_turn_ids" in dose.metadata:
            sel.targeted_turn_ids = set(dose.metadata["targeted_turn_ids"]) & sel.turn_ids
            targeted_arts = {inv.get(a, a) for a in dose.metadata.get("targeted_artifact_ids", [])}
            sel.targeted_artifact_ids = targeted_arts & sel.artifact_ids
        return sel

    def observe(self, turn: BenchTurn):
        tool_calls = []
        outputs = []
        for tc in turn.tool_calls:
            tool_calls.append(ToolCallRecord(tc.tool_name, tc.parameters, ""))
            outputs.append(materialize(tc.output))
        node = self.sg.inject(
            user_query=turn.user_query,
            tool_calls=tool_calls,
            agent_response=turn.agent_response,
            tool_outputs=outputs,
        )
        # Benchmark turn ids and Syringe turn ids both start at 0 and increment,
        # so they line up; record the mapping defensively anyway.
        self._bench_to_sg_turn[turn.turn_id] = node.turn_id
        # Record produced-artifact id mapping for ref translation.
        for tc, sg_tc in zip(turn.tool_calls, node.tool_calls):
            if tc.output_ref and sg_tc.artifact_id:
                self._ref_to_artifact[tc.output_ref] = sg_tc.artifact_id
