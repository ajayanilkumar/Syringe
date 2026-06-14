"""Gemini chat model via the google-genai SDK.

Default model: ``gemini-2.5-flash`` (fast + cheap, ideal for summaries).
Use ``gemini-2.5-pro`` for higher-quality summaries.
"""
from __future__ import annotations

import os
from typing import Optional

from .base import LLMInterface


class GeminiLLM(LLMInterface):
    def __init__(
        self,
        model: str = "gemini-2.5-flash",
        api_key: Optional[str] = None,
        temperature: float = 0.0,
        client: Optional[object] = None,
    ):
        from google import genai
        from google.genai import types as genai_types

        self._types = genai_types
        self.model = model
        self.temperature = temperature
        if client is not None:
            self.client = client
        else:
            api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            if not api_key:
                raise ValueError(
                    "No Gemini API key. Set GEMINI_API_KEY/GOOGLE_API_KEY or pass api_key=."
                )
            self.client = genai.Client(api_key=api_key)

    def generate(self, prompt: str, max_tokens: int = 256) -> str:
        config = self._types.GenerateContentConfig(
            temperature=self.temperature,
            max_output_tokens=max_tokens,
        )
        resp = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=config,
        )
        return (resp.text or "").strip()
