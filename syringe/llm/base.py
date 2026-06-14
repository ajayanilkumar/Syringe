"""Abstract LLM interface used for summary generation."""
from __future__ import annotations

from abc import ABC, abstractmethod


class LLMInterface(ABC):
    """Minimal text-in/text-out interface for summarization tasks."""

    @abstractmethod
    def generate(self, prompt: str, max_tokens: int = 256) -> str:
        """Return generated text for a prompt."""
