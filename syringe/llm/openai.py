"""OpenAI chat model (optional alternative provider)."""
from __future__ import annotations

import os
from typing import Optional

from .base import LLMInterface


class OpenAILLM(LLMInterface):
    def __init__(self, model: str = "gpt-4o-mini", api_key: Optional[str] = None,
                 temperature: float = 0.0, client: Optional[object] = None):
        from openai import OpenAI

        self.model = model
        self.temperature = temperature
        self.client = client or OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))

    def generate(self, prompt: str, max_tokens: int = 256) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
            max_tokens=max_tokens,
        )
        return (resp.choices[0].message.content or "").strip()
