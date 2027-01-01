"""Choose the LLM and embedding model from the environment, for the CLI and MCP
server. Python callers normally build these themselves."""
from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

from . import embeddings, protocols
from .core.config import SyringeConfig
from .llm.extractive import ExtractiveLLM
from .llm.factory import make_reasoning_llm, make_summary_llm

OFFLINE = "offline"
_DEFAULT_PROTOCOL = "ResearchProtocol"      # the general-purpose one

# In the order they're tried when no provider is named.
_KEYS = {
    "openai": ("OPENAI_API_KEY",),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "anthropic": ("ANTHROPIC_API_KEY",),
}
_PACKAGES = {"openai": "openai", "gemini": "google-genai", "anthropic": "anthropic"}
_EMBEDDING_CLASSES = {
    "openai": "OpenAIEmbeddingModel",
    "gemini": "GeminiEmbeddingModel",
    OFFLINE: "HashingEmbeddingModel",
}


class ProviderError(ValueError):
    """The chosen provider can't be used; the message says how to fix it."""


def _has_key(provider: str) -> bool:
    return any(os.getenv(name) for name in _KEYS[provider])


def _detect(choices: Any) -> str:
    return next((p for p in _KEYS if p in choices and _has_key(p)), OFFLINE)


def _build(provider: str, build: Any) -> Any:
    """Run ``build``, turning a missing key or package into a clear error."""
    if provider in _KEYS and not _has_key(provider):
        raise ProviderError(f"{provider} needs an API key: set {' or '.join(_KEYS[provider])}")
    try:
        return build()
    except ImportError as error:
        package = _PACKAGES.get(provider, error.name or provider)
        raise ProviderError(
            f"{provider} needs the {package!r} package: pip install {package} "
            "(or set SYRINGE_LLM_PROVIDER=offline and SYRINGE_EMBEDDING_PROVIDER=offline)"
        ) from error


def llm_provider() -> str:
    return (os.getenv("SYRINGE_LLM_PROVIDER") or _detect(_KEYS)).lower()


def _embedding_model(saved: Optional[str]) -> Any:
    """``saved`` describes the model an existing session was built with. It wins
    over the environment, because vectors from two models can't be compared."""
    if saved:
        provider = next((p for p, cls in _EMBEDDING_CLASSES.items()
                         if saved.startswith(cls + "(")), None)
        if provider is None:
            raise ProviderError(f"this session uses {saved}, which is only available from Python")
    else:
        provider = (os.getenv("SYRINGE_EMBEDDING_PROVIDER") or _detect(_EMBEDDING_CLASSES)).lower()
        if provider not in _EMBEDDING_CLASSES:
            raise ProviderError(f"unknown embedding provider {provider!r}; "
                                f"choose from {', '.join(_EMBEDDING_CLASSES)}")
    return _build(provider, lambda: getattr(embeddings, _EMBEDDING_CLASSES[provider])())


def build_setup(saved_protocol: Optional[str] = None,
                saved_embedding: Optional[str] = None) -> Tuple[str, Dict[str, Any]]:
    """``(llm provider name, Syringe constructor arguments)``. Pass the saved
    values when reopening a session, so it's rebuilt the way it was created."""
    protocol = saved_protocol or _DEFAULT_PROTOCOL
    if protocol not in protocols.__all__:
        raise ProviderError(f"this session uses {protocol}, which is only available from Python")
    provider = llm_provider()
    setup = {"protocol": getattr(protocols, protocol)(),
             "embedding_model": _embedding_model(saved_embedding)}
    if provider == OFFLINE:
        return provider, {**setup, "llm": ExtractiveLLM(),
                          "config": SyringeConfig(generate_summaries=False)}
    return provider, {
        **setup, "config": SyringeConfig(),
        "summary_llm": _build(provider, lambda: make_summary_llm(provider=provider)),
        "reasoning_llm": _build(provider, lambda: make_reasoning_llm(provider=provider)),
    }
