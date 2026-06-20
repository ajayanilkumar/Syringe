"""Gemini Batch API client — for the INDEPENDENT passes only (50% cheaper).

WHAT BATCH CAN AND CANNOT DO (read before using)
------------------------------------------------
Gemini's Batch API is async: submit a JSONL/inline job of *self-contained*
requests -> wait minutes/hours -> fetch all results. Every request must be known
up front.

This makes it INCOMPATIBLE with our stateful agent rollouts: each CoSQL/AppWorld/
tau turn (and each Syringe draw()/inject()) depends on the PREVIOUS turn's result,
so we cannot know turn t+1's prompt until turn t returns. You CANNOT batch a
sequential agentic loop call-by-call. (Anyone claiming "batch the whole eval"
hasn't hit this wall.)

What IS batchable — and where most of the token volume actually is:
1. **The judge pass** (convmem + CoSQL): every QA judgment is independent and known
   after the rollout. One big batch at -50%.
2. **The convmem answer pass**: memory is built once per block, so all questions'
   `context(q)` can be assembled first, then all answer-generations submitted as one
   batch. Independent across questions.

The sequential rollouts stay synchronous (`GeminiLLM`), ideally with concurrency.

This module provides ``GeminiBatchClient.generate_many(prompts)`` -> ordered list
of text completions, hiding submit/poll/fetch. Use it for (1) and (2).
"""
from __future__ import annotations

import os
import time
from typing import List, Optional


class GeminiBatchClient:
    """Submit many independent prompts as ONE Gemini batch job (-50% cost).

    Order-preserving: we key each request by its index and reassemble by key, so a
    completion is matched to its prompt even if the service reorders responses.
    """

    def __init__(
        self,
        model: str = "gemini-3.5-flash",
        api_key: Optional[str] = None,
        temperature: float = 0.0,
        thinking_budget: Optional[int] = 0,
        poll_seconds: int = 30,
        max_wait_seconds: int = 24 * 3600,
        client: Optional[object] = None,
    ):
        from google import genai
        from google.genai import types as genai_types

        self._types = genai_types
        self.model = model
        self.temperature = temperature
        self.thinking_budget = thinking_budget
        self.poll_seconds = poll_seconds
        self.max_wait_seconds = max_wait_seconds
        if client is not None:
            self.client = client
        else:
            api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            if not api_key:
                raise ValueError(
                    "No Gemini API key. Set GEMINI_API_KEY/GOOGLE_API_KEY or pass api_key=."
                )
            self.client = genai.Client(api_key=api_key)

    def _gen_config(self, max_tokens: int):
        kwargs = dict(temperature=self.temperature, max_output_tokens=max_tokens)
        if self.thinking_budget is not None:
            try:
                kwargs["thinking_config"] = self._types.ThinkingConfig(
                    thinking_budget=self.thinking_budget)
            except Exception:
                pass
        return self._types.GenerateContentConfig(**kwargs)

    def generate_many(self, prompts: List[str], max_tokens: int = 256,
                      progress: bool = True) -> List[str]:
        """Submit all ``prompts`` as one batch job; block until done; return the
        completions in the SAME order as ``prompts``. Empty input -> empty list.
        Per-request failures yield an empty string at that index (never raises for
        a single bad request, so one failure can't void the whole batch)."""
        if not prompts:
            return []

        cfg = self._gen_config(max_tokens)
        # key each request by index so we can reorder results deterministically.
        inline = [
            {
                "key": str(i),
                "request": {
                    "contents": [{"parts": [{"text": p}], "role": "user"}],
                    "config": cfg,
                },
            }
            for i, p in enumerate(prompts)
        ]

        job = self.client.batches.create(
            model=self.model, src=inline,
            config={"display_name": f"syringe-batch-{len(prompts)}"})
        name = job.name
        if progress:
            print(f"[batch] submitted {len(prompts)} reqs as {name}")

        completed = {"JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED",
                     "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"}
        waited = 0
        job = self.client.batches.get(name=name)
        while job.state.name not in completed:
            if waited >= self.max_wait_seconds:
                raise TimeoutError(f"batch {name} not done after {waited}s "
                                   f"(state={job.state.name})")
            time.sleep(self.poll_seconds)
            waited += self.poll_seconds
            job = self.client.batches.get(name=name)
            if progress:
                print(f"[batch] {name} state={job.state.name} ({waited}s)")

        if job.state.name != "JOB_STATE_SUCCEEDED":
            raise RuntimeError(f"batch {name} ended {job.state.name}")

        # Reassemble by key -> index. Results may be inline or in a result file.
        out = [""] * len(prompts)
        responses = getattr(job.dest, "inlined_responses", None) or []
        for item in responses:
            key = getattr(item, "key", None)
            idx = int(key) if (key is not None and str(key).isdigit()) else None
            resp = getattr(item, "response", None)
            text = ""
            if resp is not None:
                text = (getattr(resp, "text", None) or "")
            if idx is not None and 0 <= idx < len(out):
                out[idx] = (text or "").strip()
        return out
