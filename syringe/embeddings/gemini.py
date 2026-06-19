"""Gemini embedding model via the google-genai SDK.

Uses the Gemini API (``GEMINI_API_KEY`` / ``GOOGLE_API_KEY``) by default.
Default model: ``gemini-embedding-001``.
"""
from __future__ import annotations

import os
from typing import List, Optional

import numpy as np

from .base import EmbeddingModel


class GeminiEmbeddingModel(EmbeddingModel):
    def __init__(
        self,
        model: str = "gemini-embedding-001",
        api_key: Optional[str] = None,
        output_dim: Optional[int] = None,
        client: Optional[object] = None,
    ):
        from google import genai  # imported lazily so the dep stays optional
        from google.genai import types as genai_types

        self._types = genai_types
        self.model = model
        self.output_dim = output_dim
        if client is not None:
            self.client = client
        else:
            api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            if not api_key:
                raise ValueError(
                    "No Gemini API key. Set GEMINI_API_KEY/GOOGLE_API_KEY or pass api_key=."
                )
            self.client = genai.Client(api_key=api_key)

    def _config(self):
        if self.output_dim is not None:
            return self._types.EmbedContentConfig(output_dimensionality=self.output_dim)
        return None

    def embed(self, text: str) -> np.ndarray:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: List[str]) -> List[np.ndarray]:
        # Gemini rejects empty content ("EmbedContentRequest.content contains an
        # empty Part"). Substitute a single space for empty/whitespace inputs so a
        # blank turn never crashes the caller (it just yields a ~uninformative vec).
        safe = [t if (t and t.strip()) else " " for t in texts]
        resp = self.client.models.embed_content(
            model=self.model,
            contents=safe,
            config=self._config(),
        )
        return [np.asarray(e.values, dtype=np.float32) for e in resp.embeddings]
