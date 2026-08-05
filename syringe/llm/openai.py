"""OpenAI chat model.

Default provider for Syringe. Uses the chat.completions API with
``max_completion_tokens`` (the newer gpt-5.x family rejects ``max_tokens``).
Native structured output goes through ``beta.chat.completions.parse`` with a
pydantic ``response_format``; a prompt-embedded-JSON fallback (the base class)
covers any model/param that doesn't support it. Transient errors
(429/500/503/timeout) are retried with backoff so a momentary hiccup doesn't
crash a whole eval task — mirrors the Gemini client's resilience.
"""
from __future__ import annotations

import os
from typing import Optional

from .base import LLMInterface


class OpenAILLM(LLMInterface):
    def __init__(self, model: str = "gpt-5.4-mini", api_key: Optional[str] = None,
                 temperature: float = 0.0, client: Optional[object] = None):
        from openai import OpenAI

        self.model = model
        self.temperature = temperature
        # Some models reject a non-default temperature; discovered lazily and
        # then omitted on subsequent calls.
        self._temperature_unsupported = False
        self.client = client or OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))

    def _call_with_retry(self, fn, attempts: int = 4):
        """Retry transient API errors, then HALT the run rather than degrade.

        Delegates to the shared bounded-retry policy (syringe/eval/api_guard):
        at most SYRINGE_API_MAX_RETRIES (default 2) retries, after which an
        APIUnavailable is raised. That is deliberately fatal — the old
        behaviour let the exception reach each runner's per-unit try/except,
        which scored the unit 0.0 and continued, so a sustained outage spent
        the remaining budget manufacturing false zeros.

        ``attempts`` is kept for callers that pass it, but the policy's own
        limit wins so the cap is enforced in exactly one place.
        """
        from ..eval.api_guard import call_with_policy
        return call_with_policy(fn, what=f"OpenAI {self.model}")

    def _kwargs(self, max_tokens: int) -> dict:
        kwargs = dict(model=self.model, max_completion_tokens=max_tokens)
        if not self._temperature_unsupported:
            kwargs["temperature"] = self.temperature
        return kwargs

    def generate(self, prompt: str, max_tokens: int = 256) -> str:
        def _call():
            return self.client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                **self._kwargs(max_tokens))
        try:
            resp = self._call_with_retry(_call)
        except Exception as e:
            # A model that rejects a custom temperature: retry once without it.
            if "temperature" in str(e).lower() and not self._temperature_unsupported:
                self._temperature_unsupported = True
                resp = self._call_with_retry(_call)
            else:
                raise
        return (resp.choices[0].message.content or "").strip()

    def generate_structured(self, prompt, schema, max_tokens: int = 1024):
        """Native structured output via ``beta.chat.completions.parse`` with a
        pydantic ``response_format``. Falls back to the base prompt-embedded-JSON
        path on any error (older models, param rejections, refusals)."""
        def _call():
            return self.client.beta.chat.completions.parse(
                messages=[{"role": "user", "content": prompt}],
                response_format=schema, **self._kwargs(max_tokens))
        try:
            resp = self._call_with_retry(_call)
            parsed = resp.choices[0].message.parsed
            if isinstance(parsed, schema):
                return parsed
            # Parsed came back empty/None (e.g. a refusal) — fall through.
            raise ValueError("structured parse returned no object")
        except Exception as e:
            if "temperature" in str(e).lower() and not self._temperature_unsupported:
                self._temperature_unsupported = True
                try:
                    resp = self._call_with_retry(_call)
                    parsed = resp.choices[0].message.parsed
                    if isinstance(parsed, schema):
                        return parsed
                except Exception:
                    pass
            return super().generate_structured(prompt, schema, max_tokens=max_tokens)
