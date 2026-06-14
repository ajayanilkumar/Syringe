"""Dependency-free fallback "LLM" that produces extractive summaries.

Used when ``config.generate_summaries`` is False or no provider is configured.
It does not call any model — it heuristically extracts salient lines from the
prompt so the pipeline runs end-to-end (and tests stay deterministic/offline).
"""
from __future__ import annotations

import re

from .base import LLMInterface


class ExtractiveLLM(LLMInterface):
    def generate(self, prompt: str, max_tokens: int = 256) -> str:
        # Pull the content after the last labelled section ("Summary:", etc.).
        # Otherwise, take the most information-dense lines from the prompt body.
        lines = [ln.strip() for ln in prompt.splitlines() if ln.strip()]
        # Prefer lines describing the user ask / tools / response.
        keep = []
        for ln in lines:
            low = ln.lower()
            if low.endswith(":") and len(low) < 30:
                continue  # skip bare headers like "Summary:"
            if any(k in low for k in ("user", "tool", "response", "turn", "loaded",
                                       "summary:", "result")):
                keep.append(re.sub(r"^(user asked|response|tools used|new turn[^:]*):\s*",
                                    "", ln, flags=re.IGNORECASE))
        text = " ".join(keep[:4]) if keep else " ".join(lines[:2])
        char_budget = max_tokens * 4
        return text[:char_budget].strip()
