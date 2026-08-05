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
        # Bounded retry + hard stop (same policy as the LLM path), and report
        # usage to the spend meter. Embeddings are cheap per call but there is
        # one on every ingested turn and every draw, so leaving them unmetered
        # understated real campaign spend.
        from ..eval.api_guard import call_with_policy

        resp = call_with_policy(
            lambda: self.client.embeddings.create(model=self.model, input=texts),
            what=f"OpenAI embeddings {self.model}")
        from ..eval.spend import METER, BudgetExceeded
        if METER is not None:
            try:
                METER.record(self.model, getattr(resp, "usage", None))
            except BudgetExceeded:
                raise                  # a tripped cap must stop the run
            except Exception:
                pass                   # accounting must never break a run
        return [np.asarray(d.embedding, dtype=np.float32) for d in resp.data]
