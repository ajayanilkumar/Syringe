"""HuggingFace providers: remote Inference API + self-hosted local transformers.

Two backends, same ``LLMInterface`` surface:

- ``HuggingFaceAPILLM`` — calls a hosted model over HTTP via
  ``huggingface_hub.InferenceClient``. Works with the HF Inference API, HF
  Inference Endpoints, or ANY OpenAI-/TGI-compatible server via ``base_url``
  (e.g. a self-hosted Text-Generation-Inference or vLLM endpoint). API-key
  based; no local compute.
- ``HuggingFaceLocalLLM`` — loads the model in-process with ``transformers``
  (self-hosted, needs the weights + compute). Lazy singleton pipeline per model.

Both rely on the base class's prompt-embedded-JSON ``generate_structured`` (open
models rarely have a reliable native structured-output mode); the base parser
degrades gracefully. Optional deps, imported lazily.
"""
from __future__ import annotations

import os
from typing import Optional

from .base import LLMInterface


class HuggingFaceAPILLM(LLMInterface):
    """Remote HF-hosted (or any TGI/OpenAI-compatible) chat model.

    ``model``: HF repo id (e.g. ``meta-llama/Llama-3.1-8B-Instruct``).
    ``base_url``: point at a self-hosted TGI/vLLM endpoint instead of the HF API.
    ``api_key``: HF token (``HF_TOKEN``/``HUGGINGFACEHUB_API_TOKEN``) or your
    endpoint's key.
    """

    def __init__(self, model: str, api_key: Optional[str] = None,
                 base_url: Optional[str] = None, temperature: float = 0.0,
                 client: Optional[object] = None):
        self.model = model
        self.temperature = temperature
        if client is not None:
            self.client = client
        else:
            from huggingface_hub import InferenceClient
            token = (api_key or os.getenv("HF_TOKEN")
                     or os.getenv("HUGGINGFACEHUB_API_TOKEN"))
            # base_url lets a self-hosted endpoint stand in for the HF API.
            self.client = InferenceClient(model=None if base_url else model,
                                          base_url=base_url, token=token)

    def generate(self, prompt: str, max_tokens: int = 256) -> str:
        resp = self.client.chat_completion(
            messages=[{"role": "user", "content": prompt}],
            model=self.model, max_tokens=max_tokens, temperature=self.temperature)
        return (resp.choices[0].message.content or "").strip()


class HuggingFaceLocalLLM(LLMInterface):
    """Self-hosted local model via ``transformers`` (loaded in-process).

    Heavier: downloads/loads weights and runs on local CPU/GPU. Pipelines are
    cached per (model, dtype, device) so repeated construction is cheap.
    """

    _PIPELINES: dict = {}

    def __init__(self, model: str, temperature: float = 0.0,
                 device: Optional[str] = None, dtype: str = "auto",
                 max_new_tokens_cap: int = 2048):
        self.model = model
        self.temperature = temperature
        self.device = device
        self.dtype = dtype
        self.max_new_tokens_cap = max_new_tokens_cap
        self._pipe = None  # lazy: don't load weights until first generate()

    def _pipeline(self):
        if self._pipe is not None:
            return self._pipe
        key = (self.model, self.dtype, self.device)
        pipe = self._PIPELINES.get(key)
        if pipe is None:
            from transformers import pipeline
            kwargs = dict(model=self.model, torch_dtype=self.dtype)
            if self.device is not None:
                kwargs["device_map"] = self.device
            pipe = pipeline("text-generation", **kwargs)
            self._PIPELINES[key] = pipe
        self._pipe = pipe
        return pipe

    def generate(self, prompt: str, max_tokens: int = 256) -> str:
        pipe = self._pipeline()
        messages = [{"role": "user", "content": prompt}]
        do_sample = self.temperature > 0
        gen_kwargs = dict(max_new_tokens=min(max_tokens, self.max_new_tokens_cap),
                          do_sample=do_sample, return_full_text=False)
        if do_sample:
            gen_kwargs["temperature"] = self.temperature
        out = pipe(messages, **gen_kwargs)
        # transformers returns [{"generated_text": ...}]; with chat input the
        # generated_text may be a message list — normalize to the assistant text.
        text = out[0]["generated_text"]
        if isinstance(text, list):
            text = text[-1].get("content", "") if text else ""
        return (text or "").strip()
