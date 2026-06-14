"""ToolTurnBench data model and JSON (de)serialization.

A benchmark is a list of ``BenchSession``. Each session is a sequence of
``BenchTurn``. From turn index >= ``min_annotated_turn`` (default 3) each turn
carries a ``GoldAnnotation`` describing which past turns/artifacts must be in
context, the reference type, and difficulty (per paper strategy Section 8.2).

Tool outputs are stored as JSON-able payloads with a ``kind`` discriminator so
the benchmark is portable. ``materialize`` turns a payload into a live object
(e.g. a pandas DataFrame) for a protocol to ingest.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class ReferenceType(str, Enum):
    EXPLICIT = "explicit"            # pattern-based ("from earlier")
    SEMANTIC = "semantic"           # same topic, different words
    ENTITY = "entity_overlap"       # mentions the same data (columns/tables)
    NONE = "none"                   # independent turn


class DifficultyLevel(str, Enum):
    EASY = "easy"       # last turn
    MEDIUM = "medium"   # same cluster, 3-5 turns back
    HARD = "hard"       # different cluster, 10+ turns back


@dataclass
class GoldAnnotation:
    """Gold-standard context requirement for a single turn."""

    required_turns: List[int] = field(default_factory=list)
    required_artifacts: List[str] = field(default_factory=list)
    reference_type: ReferenceType = ReferenceType.NONE
    difficulty: DifficultyLevel = DifficultyLevel.EASY

    def to_dict(self) -> Dict[str, Any]:
        return {
            "required_turns": self.required_turns,
            "required_artifacts": self.required_artifacts,
            "reference_type": self.reference_type.value,
            "difficulty": self.difficulty.value,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "GoldAnnotation":
        return cls(
            required_turns=d.get("required_turns", []),
            required_artifacts=d.get("required_artifacts", []),
            reference_type=ReferenceType(d.get("reference_type", "none")),
            difficulty=DifficultyLevel(d.get("difficulty", "easy")),
        )


@dataclass
class BenchToolCall:
    tool_name: str
    parameters: Dict[str, Any] = field(default_factory=dict)
    # Output payload: {"kind": "dataframe"|"text"|"json"|"none", ...}
    output: Optional[Dict[str, Any]] = None
    # Stable id so gold annotations can reference a produced artifact.
    output_ref: Optional[str] = None


@dataclass
class BenchTurn:
    turn_id: int
    user_query: str
    tool_calls: List[BenchToolCall] = field(default_factory=list)
    agent_response: str = ""
    gold: Optional[GoldAnnotation] = None


@dataclass
class BenchSession:
    session_id: str
    domain: str                      # "data_analytics" | "software_eng" | "research"
    turns: List[BenchTurn] = field(default_factory=list)
    min_annotated_turn: int = 3

    def annotated_turns(self) -> List[BenchTurn]:
        return [t for t in self.turns if t.gold is not None]


# --------------------------------------------------------------------------- #
# Payload materialization
# --------------------------------------------------------------------------- #

def materialize(payload: Optional[Dict[str, Any]]) -> Any:
    """Turn a JSON output payload into a live object for a protocol to ingest."""
    if payload is None:
        return None
    kind = payload.get("kind", "none")
    if kind == "none":
        return None
    if kind == "dataframe":
        import pandas as pd

        return pd.DataFrame(payload["data"])
    if kind in ("text", "sql"):
        return payload.get("value", "")
    if kind == "json":
        return payload.get("value")
    if kind == "documents":
        return payload.get("value", [])
    return payload.get("value")


# --------------------------------------------------------------------------- #
# (De)serialization
# --------------------------------------------------------------------------- #

def _turn_to_dict(t: BenchTurn) -> Dict[str, Any]:
    return {
        "turn_id": t.turn_id,
        "user_query": t.user_query,
        "tool_calls": [
            {"tool_name": tc.tool_name, "parameters": tc.parameters,
             "output": tc.output, "output_ref": tc.output_ref}
            for tc in t.tool_calls
        ],
        "agent_response": t.agent_response,
        "gold": t.gold.to_dict() if t.gold else None,
    }


def _turn_from_dict(d: Dict[str, Any]) -> BenchTurn:
    return BenchTurn(
        turn_id=d["turn_id"],
        user_query=d["user_query"],
        tool_calls=[
            BenchToolCall(
                tool_name=tc["tool_name"],
                parameters=tc.get("parameters", {}),
                output=tc.get("output"),
                output_ref=tc.get("output_ref"),
            )
            for tc in d.get("tool_calls", [])
        ],
        agent_response=d.get("agent_response", ""),
        gold=GoldAnnotation.from_dict(d["gold"]) if d.get("gold") else None,
    )


def session_to_dict(s: BenchSession) -> Dict[str, Any]:
    return {
        "session_id": s.session_id,
        "domain": s.domain,
        "min_annotated_turn": s.min_annotated_turn,
        "turns": [_turn_to_dict(t) for t in s.turns],
    }


def session_from_dict(d: Dict[str, Any]) -> BenchSession:
    return BenchSession(
        session_id=d["session_id"],
        domain=d["domain"],
        min_annotated_turn=d.get("min_annotated_turn", 3),
        turns=[_turn_from_dict(t) for t in d.get("turns", [])],
    )


def save_benchmark(sessions: List[BenchSession], path: str) -> None:
    with open(path, "w") as f:
        json.dump([session_to_dict(s) for s in sessions], f, indent=2)


def load_benchmark(path: str) -> List[BenchSession]:
    with open(path) as f:
        return [session_from_dict(d) for d in json.load(f)]
