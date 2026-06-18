"""Gemini chat model via the google-genai SDK.

Default model: ``gemini-2.5-flash`` (fast + cheap, ideal for summaries).
Use ``gemini-2.5-pro`` / ``gemini-3.5-flash`` for higher quality.

Thinking models (e.g. gemini-3.x, gemini-2.5-*) spend output tokens on internal
reasoning before producing text — with a small ``max_tokens`` this can leave no
budget for the answer. We default ``thinking_budget=0`` (thinking disabled) for
predictable, decisive output in summarization/agent use; pass a positive budget
to enable it. Models that don't support the thinking config are handled
gracefully.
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
        thinking_budget: Optional[int] = 0,
        client: Optional[object] = None,
    ):
        from google import genai
        from google.genai import types as genai_types

        self._types = genai_types
        self.model = model
        self.temperature = temperature
        self.thinking_budget = thinking_budget
        self._thinking_unsupported = False
        if client is not None:
            self.client = client
        else:
            api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            if not api_key:
                raise ValueError(
                    "No Gemini API key. Set GEMINI_API_KEY/GOOGLE_API_KEY or pass api_key=."
                )
            self.client = genai.Client(api_key=api_key)

    def _config(self, max_tokens: int):
        kwargs = dict(temperature=self.temperature, max_output_tokens=max_tokens)
        if self.thinking_budget is not None and not self._thinking_unsupported:
            try:
                kwargs["thinking_config"] = self._types.ThinkingConfig(
                    thinking_budget=self.thinking_budget)
            except Exception:
                self._thinking_unsupported = True
        return self._types.GenerateContentConfig(**kwargs)

    def generate(self, prompt: str, max_tokens: int = 512) -> str:
        try:
            resp = self.client.models.generate_content(
                model=self.model, contents=prompt, config=self._config(max_tokens))
        except Exception:
            # Retry once without the thinking config for models that reject it.
            if not self._thinking_unsupported:
                self._thinking_unsupported = True
                resp = self.client.models.generate_content(
                    model=self.model, contents=prompt, config=self._config(max_tokens))
            else:
                raise
        return (resp.text or "").strip()

    def generate_structured(self, prompt, schema, max_tokens: int = 1024):
        """Gemini native structured output via response_schema (JSON mode)."""
        from .base import parse_json_into

        kwargs = dict(temperature=self.temperature, max_output_tokens=max_tokens,
                      response_mime_type="application/json", response_schema=schema)
        if self.thinking_budget is not None and not self._thinking_unsupported:
            try:
                kwargs["thinking_config"] = self._types.ThinkingConfig(
                    thinking_budget=self.thinking_budget)
            except Exception:
                self._thinking_unsupported = True
        try:
            resp = self.client.models.generate_content(
                model=self.model, contents=prompt,
                config=self._types.GenerateContentConfig(**kwargs))
            # google-genai parses response_schema into .parsed when possible
            parsed = getattr(resp, "parsed", None)
            if isinstance(parsed, schema):
                return parsed
            return parse_json_into(resp.text or "", schema)
        except Exception:
            # Fall back to the prompt-embedded-JSON default.
            return super().generate_structured(prompt, schema, max_tokens=max_tokens)
