"""OpenAI embedding model (optional alternative provider)."""
from __future__ import annotations

import os
from typing import List, Optional

import numpy as np

from .base import EmbeddingModel


class OpenAIEmbeddingModel(EmbeddingModel):
    def __init__(self, model: str = "text-embedding-3-small",
                 api_key: Optional[str] = None, client: Optional[object] = None):
        from openai import OpenAI

        self.model = model
        self.client = client or OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))

    def embed(self, text: str) -> np.ndarray:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: List[str]) -> List[np.ndarray]:
        resp = self.client.embeddings.create(model=self.model, input=texts)
        return [np.asarray(d.embedding, dtype=np.float32) for d in resp.data]
