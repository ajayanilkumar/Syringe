"""GGUF local LLM via llama-cpp-python (Metal-accelerated on Apple Silicon).

Serves quantized GGUF models (e.g. Gemma 4 12B QAT 4-bit, ~7GB) fully locally —
no API, no rate limits. Uses llama.cpp's native JSON-schema-constrained
decoding for structured output, so ``generate_structured`` is RELIABLE (the
model is grammar-constrained to emit valid JSON for the pydantic schema), not
best-effort prompt parsing.

Model files live in the gitignored ``models/`` cache (see
scripts/download_local_models.py). Point ``model_path`` at a local .gguf file.
"""
from __future__ import annotations

import json
import os
from typing import Optional

from .base import LLMInterface, parse_json_into


class GGUFLocalLLM(LLMInterface):
    """llama.cpp-backed local chat model.

    ``model_path``: path to a local .gguf file.
    ``n_ctx``: context window. Default 4096 (env-overridable via
    ``SYRINGE_GGUF_N_CTX``) — the KV cache scales with n_ctx, so a smaller
    window meaningfully cuts RAM; Syringe Doses are typically ~2-4K tokens.
    Raise it for long-context work: a cascade prompt over a 60-turn session
    exceeds 4096 (smoke-found: 'Requested tokens (4562) exceed context
    window'), and eval scripts can't reach this constructor — the env var is
    the knob.
    ``n_gpu_layers``: -1 offloads all layers to Metal/GPU (fastest); 0 = CPU.
    Llama instances are cached per (path, n_ctx) so repeated construction in a
    run reuses the loaded weights.
    """

    _INSTANCES: dict = {}

    def __init__(self, model_path: str, model: Optional[str] = None,
                 n_ctx: Optional[int] = None, n_gpu_layers: int = -1,
                 temperature: float = 0.0, chat_format: Optional[str] = None,
                 verbose: bool = False):
        self.model_path = model_path
        # ``model`` kept for registry/interface symmetry (label only).
        self.model = model or model_path
        self.n_ctx = n_ctx or int(os.getenv("SYRINGE_GGUF_N_CTX", "4096"))
        self.n_gpu_layers = n_gpu_layers
        self.temperature = temperature
        self.chat_format = chat_format
        self.verbose = verbose
        self._llm = None  # lazy: don't load weights until first call

    def _get_llm(self):
        if self._llm is not None:
            return self._llm
        key = (self.model_path, self.n_ctx, self.n_gpu_layers)
        inst = self._INSTANCES.get(key)
        if inst is None:
            from llama_cpp import Llama
            kwargs = dict(model_path=self.model_path, n_ctx=self.n_ctx,
                          n_gpu_layers=self.n_gpu_layers, verbose=self.verbose)
            if self.chat_format:
                kwargs["chat_format"] = self.chat_format
            inst = Llama(**kwargs)
            self._INSTANCES[key] = inst
        self._llm = inst
        return inst

    def generate(self, prompt: str, max_tokens: int = 256) -> str:
        llm = self._get_llm()
        resp = llm.create_chat_completion(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens, temperature=self.temperature)
        return (resp["choices"][0]["message"]["content"] or "").strip()

    def generate_structured(self, prompt, schema, max_tokens: int = 1024):
        """Grammar-constrained JSON via llama.cpp's ``response_format`` with the
        pydantic model's JSON schema — the model is FORCED to emit conforming
        JSON, then parsed. Falls back to the base prompt-embedded path on any
        error (e.g. an older llama.cpp without json_schema support)."""
        llm = self._get_llm()
        try:
            resp = llm.create_chat_completion(
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens, temperature=self.temperature,
                response_format={
                    "type": "json_object",
                    "schema": schema.model_json_schema(),
                },
            )
            text = resp["choices"][0]["message"]["content"] or ""
            try:
                return schema.model_validate_json(text)
            except Exception:
                return parse_json_into(text, schema)
        except Exception:
            return super().generate_structured(prompt, schema, max_tokens=max_tokens)
