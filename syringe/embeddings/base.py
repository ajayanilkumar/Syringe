"""Abstract embedding-model interface."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

import numpy as np


class EmbeddingModel(ABC):
    """Maps text to dense vectors. Implementations wrap a provider SDK."""

    @abstractmethod
    def embed(self, text: str) -> np.ndarray:
        """Embed a single string. Returns a 1-D float32 array."""

    def embed_batch(self, texts: List[str]) -> List[np.ndarray]:
        """Embed many strings. Override for provider-native batching."""
        return [self.embed(t) for t in texts]
