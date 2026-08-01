"""LLM providers. Gemini/OpenAI/Anthropic imported lazily (optional deps).

Default provider is OpenAI (gpt-5.4-nano summaries / gpt-5.4-mini reasoning);
use ``make_summary_llm`` / ``make_reasoning_llm`` to build the two-tier cascade
LLMs from config/env rather than hardcoding a provider at each call site.
"""
from .base import LLMInterface
from .extractive import ExtractiveLLM
from .factory import make_agent_llm, make_reasoning_llm, make_summary_llm, make_tier_llms
from .registry import (create_llm, register_provider, registered_providers,
                       resolve_model, resolve_provider)
from .stub import StubRetrievalLLM
from .tracing import TracingLLM, unwrap

__all__ = ["LLMInterface", "ExtractiveLLM", "StubRetrievalLLM",
           "TracingLLM", "unwrap",
           "create_llm", "register_provider", "registered_providers",
           "resolve_provider", "resolve_model",
           "make_summary_llm", "make_reasoning_llm", "make_agent_llm", "make_tier_llms",
           "GeminiLLM", "GeminiBatchClient", "OpenAILLM", "AnthropicLLM",
           "HuggingFaceAPILLM", "HuggingFaceLocalLLM", "GGUFLocalLLM"]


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
    if name == "HuggingFaceAPILLM":
        from .huggingface import HuggingFaceAPILLM
        return HuggingFaceAPILLM
    if name == "HuggingFaceLocalLLM":
        from .huggingface import HuggingFaceLocalLLM
        return HuggingFaceLocalLLM
    if name == "GGUFLocalLLM":
        from .gguf import GGUFLocalLLM
        return GGUFLocalLLM
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
