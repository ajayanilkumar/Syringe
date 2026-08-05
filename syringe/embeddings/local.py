"""Dependency-free fallback embedders.

``HashingEmbeddingModel`` is a deterministic bag-of-words hashing embedder.
It needs no API key or model download, so it is the default used in tests
and the worked example. Quality is low — use a real provider in production.

``SentenceTransformerEmbeddingModel`` wraps sentence-transformers if installed.
"""
from __future__ import annotations

import hashlib
import re
from typing import List, Optional

import numpy as np

from .base import EmbeddingModel

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


class HashingEmbeddingModel(EmbeddingModel):
    def __init__(self, dim: int = 256, seed: int = 17):
        self.dim = dim
        self.seed = seed

    def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = _TOKEN_RE.findall(text.lower())
        for tok in tokens:
            # blake2b, not the builtin hash(): CPython randomises str/bytes
            # hashing per process (PEP 456), and tuple hashing inherits that
            # randomisation — so hash((self.seed, tok)) varied on every
            # interpreter start and `seed` pinned nothing. Feature indices, and
            # therefore every downstream similarity, must be stable across
            # processes for runs to be reproducible.
            h = int.from_bytes(
                hashlib.blake2b(f"{self.seed}:{tok}".encode("utf-8"),
                                digest_size=8).digest(), "big")
            idx = h % self.dim
            sign = 1.0 if (h >> 32) & 1 else -1.0
            vec[idx] += sign
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec


class SentenceTransformerEmbeddingModel(EmbeddingModel):
    def __init__(self, model: str = "all-MiniLM-L6-v2", device: Optional[str] = None):
        import os
        from sentence_transformers import SentenceTransformer

        # A relative path like "models/bge-base-en-v1.5" is otherwise mistaken for
        # a HuggingFace repo id (-> 401) when the CWD isn't the repo root (e.g. a
        # notebook). If it resolves to an existing local dir, pass the ABSOLUTE
        # path so it always loads offline regardless of CWD.
        if os.path.isdir(model):
            model = os.path.abspath(model)

        self._model = SentenceTransformer(model, device=device)

    def embed(self, text: str) -> np.ndarray:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: List[str]) -> List[np.ndarray]:
        arr = self._model.encode(texts, normalize_embeddings=True)
        return [np.asarray(v, dtype=np.float32) for v in arr]
