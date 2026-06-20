"""LLM providers. Gemini/OpenAI/Anthropic imported lazily (optional deps)."""
from .base import LLMInterface
from .extractive import ExtractiveLLM
from .stub import StubRetrievalLLM

__all__ = ["LLMInterface", "ExtractiveLLM", "StubRetrievalLLM",
           "GeminiLLM", "GeminiBatchClient", "OpenAILLM", "AnthropicLLM"]


def __getattr__(name):
    if name == "GeminiLLM":
        from .gemini import GeminiLLM
        return GeminiLLM
    if name == "GeminiBatchClient":
        from .gemini_batch import GeminiBatchClient
        return GeminiBatchClient
    if name == "OpenAILLM":
        from .openai import OpenAILLM
        return OpenAILLM
    if name == "AnthropicLLM":
        from .anthropic import AnthropicLLM
        return AnthropicLLM
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
