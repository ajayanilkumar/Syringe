"""Pydantic models for eval scoring + results — deterministic, low measurement error.

Every place we *score* a benchmark or *parse a backend's result* goes through a
validated Pydantic model here, so a malformed/unexpected payload raises (or is
explicitly handled) rather than silently scoring zero. This was motivated by a
real bug: AppWorld's /evaluate returned a string report and our code read
``.get("success")`` on it -> every task silently scored TGC=0.

Design:
- Each benchmark has a typed per-unit result (CoSQLTurnResult, AppWorldTaskResult,
  TauTaskResult) and a session/aggregate model.
- ``AppWorldEvalReport`` validates the raw server eval dict; if it doesn't match,
  validation fails loudly instead of defaulting to "not successful".
- ``ScoredRecord`` is the checkpoint payload (one per condition x unit), so the
  JSONL checkpoint is schema-validated on read and write.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


# --------------------------------------------------------------------------- #
# Backend-result validation (raw payloads from benchmark servers/checkers)
# --------------------------------------------------------------------------- #

class AppWorldEvalReport(BaseModel):
    """Validates AppWorld's /evaluate dict (report=False form).

    Strict on the fields we score on. If the payload is a string report or is
    missing ``success``, validation fails -> the caller knows scoring is broken
    instead of silently recording a 0.
    """

    success: bool
    num_tests: Optional[int] = None
    difficulty: Optional[int] = None
    passes: List[Dict[str, Any]] = Field(default_factory=list)
    failures: List[Dict[str, Any]] = Field(default_factory=list)

    @classmethod
    def from_server_output(cls, raw: Any) -> "AppWorldEvalReport":
        """Parse the server's /evaluate ``output`` field. Raises ValueError with a
        clear message if it's the unparseable string-report form."""
        if isinstance(raw, str):
            raise ValueError(
                "AppWorld /evaluate returned a STRING report (call with "
                "report=False to get a parseable dict with a 'success' field).")
        if not isinstance(raw, dict):
            raise ValueError(f"AppWorld /evaluate output is not a dict: {type(raw)}")
        return cls.model_validate(raw)


# --------------------------------------------------------------------------- #
# Per-unit scored results
# --------------------------------------------------------------------------- #

class TurnScore(BaseModel):
    """One scored turn (e.g. CoSQL turn): correct / incorrect + provenance."""

    index: int
    correct: bool
    is_callback: bool = False
    callback_distance: Optional[int] = None
    prompt_tokens: int = 0


class CoSQLDialogueResult(BaseModel):
    condition: str
    dialogue_id: str
    db: str
    turns: List[TurnScore] = Field(default_factory=list)
    error: Optional[str] = None

    @property
    def accuracy(self) -> float:
        scored = [t for t in self.turns if not t.is_callback or True]
        return (sum(1 for t in self.turns if t.correct) / len(self.turns)
                if self.turns else float("nan"))

    @property
    def callback_accuracy(self) -> Optional[float]:
        cbs = [t for t in self.turns if t.is_callback]
        return (sum(1 for t in cbs if t.correct) / len(cbs)) if cbs else None


class AppWorldTaskResult(BaseModel):
    condition: str
    task_id: str
    tgc: float = Field(..., ge=0.0, le=1.0)
    steps: int = 0
    avg_prompt_tokens: float = float("nan")
    answer_submitted: bool = False     # did the agent call complete_task(answer=)?
    error: Optional[str] = None


class TauTaskResult(BaseModel):
    condition: str
    task_index: int
    reward: float = Field(..., ge=0.0, le=1.0)
    steps: int = 0
    avg_prompt_tokens: float = float("nan")
    error: Optional[str] = None

    @property
    def passed(self) -> bool:
        return self.reward > 0


# --------------------------------------------------------------------------- #
# Checkpoint record (the validated JSONL payload)
# --------------------------------------------------------------------------- #

class ScoredRecord(BaseModel):
    """The schema written to / read from the JSONL checkpoint, per (condition,
    unit). ``reward`` is the primary scalar (TGC / exec-accuracy / pass) so the
    generic checkpoint summary works across benchmarks."""

    condition: str
    unit_id: str
    reward: float
    metrics: Dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None

    @field_validator("reward")
    @classmethod
    def _finite_reward(cls, v: float) -> float:
        # reward must be a real number in [0,1] for these benchmarks
        if v != v or v < 0 or v > 1:
            raise ValueError(f"reward must be in [0,1], got {v}")
        return v
