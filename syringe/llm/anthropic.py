"""Anthropic Claude chat model (optional alternative provider)."""
from __future__ import annotations

import os
from typing import Optional

from .base import LLMInterface


class AnthropicLLM(LLMInterface):
    def __init__(self, model: str = "claude-haiku-4-5-20251001",
                 api_key: Optional[str] = None, temperature: float = 0.0,
                 client: Optional[object] = None):
        import anthropic

        self.model = model
        self.temperature = temperature
        self.client = client or anthropic.Anthropic(api_key=api_key or os.getenv("ANTHROPIC_API_KEY"))

    def generate(self, prompt: str, max_tokens: int = 256) -> str:
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            temperature=self.temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(block.text for block in resp.content if hasattr(block, "text")).strip()
