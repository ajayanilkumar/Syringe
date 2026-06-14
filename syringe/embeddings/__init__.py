"""Embedding providers. Gemini is imported lazily so google-genai stays optional."""
from .base import EmbeddingModel
from .local import HashingEmbeddingModel, SentenceTransformerEmbeddingModel

__all__ = [
    "EmbeddingModel",
    "HashingEmbeddingModel",
    "SentenceTransformerEmbeddingModel",
    "GeminiEmbeddingModel",
    "OpenAIEmbeddingModel",
]


def __getattr__(name):
    if name == "GeminiEmbeddingModel":
        from .gemini import GeminiEmbeddingModel
        return GeminiEmbeddingModel
    if name == "OpenAIEmbeddingModel":
        from .openai import OpenAIEmbeddingModel
        return OpenAIEmbeddingModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
