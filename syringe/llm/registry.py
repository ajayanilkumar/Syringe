"""Provider registry — the single onboarding + switching point for LLM providers.

Goal: switching the LLM provider for the WHOLE system (cascade tiers *and*
benchmark agents, in scripts and notebooks) is one string —
``SYRINGE_LLM_PROVIDER=openai|gemini|anthropic|huggingface|huggingface-local``
(or ``SyringeConfig.llm_provider``). Onboarding a NEW provider is: write an
``LLMInterface`` subclass, then one ``register_provider(...)`` call giving its
builder + role→model defaults. No call site changes.

Concepts
--------
- **provider**: a registered backend ("openai", "gemini", ...).
- **role**: which tier the model serves — ``"summary"`` (light cascade),
  ``"reasoning"`` (heavy cascade), or ``"agent"`` (the benchmark agent's own
  code-gen/answer model). Each provider declares a default model per role, so
  ``create_llm(role="summary")`` picks the right small model for whatever
  provider is active.
- **create_llm(...)**: the one entry point everything calls.

Resolution precedence (highest first) for both provider and model:
  1. explicit argument
  2. environment variable (SYRINGE_LLM_PROVIDER / SYRINGE_<ROLE>_MODEL)
  3. SyringeConfig default (llm_provider / summary_model / reasoning_model)
  4. the provider's built-in role default
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, Dict, Optional

from ..core.config import SyringeConfig
from .base import LLMInterface

# A builder takes (model, **kwargs) and returns an LLMInterface.
Builder = Callable[..., LLMInterface]

VALID_ROLES = ("summary", "reasoning", "agent")


@dataclass
class ProviderSpec:
    name: str
    builder: Builder
    role_defaults: Dict[str, str]     # role -> default model name


_REGISTRY: Dict[str, ProviderSpec] = {}


def register_provider(name: str, builder: Builder,
                      role_defaults: Dict[str, str]) -> None:
    """Register (or override) a provider. ``role_defaults`` must cover every role
    in ``VALID_ROLES`` so ``create_llm(role=...)`` always resolves a model."""
    missing = [r for r in VALID_ROLES if r not in role_defaults]
    if missing:
        raise ValueError(f"provider {name!r} missing role defaults for {missing}")
    _REGISTRY[name.lower()] = ProviderSpec(name.lower(), builder, dict(role_defaults))


def registered_providers() -> Dict[str, ProviderSpec]:
    _ensure_builtins()
    return dict(_REGISTRY)


def resolve_provider(provider: Optional[str] = None,
                     config: Optional[SyringeConfig] = None) -> str:
    config = config or SyringeConfig()
    return (provider or os.getenv("SYRINGE_LLM_PROVIDER")
            or config.llm_provider or "openai").lower()


def _config_model_for_role(role: str, config: SyringeConfig, provider: str) -> Optional[str]:
    """Config's summary_model/reasoning_model names are provider-SPECIFIC (e.g.
    'gpt-5.4-nano'), so they only apply when the active provider matches the
    config's own llm_provider. Switching provider therefore falls through to
    that provider's role default rather than carrying an OpenAI model name into
    Gemini/Anthropic/HF. Agent role has no config field."""
    if (config.llm_provider or "").lower() != provider:
        return None
    if role == "summary":
        return config.summary_model
    if role == "reasoning":
        return config.reasoning_model
    return None


def resolve_model(role: str, provider: str,
                  model: Optional[str] = None,
                  config: Optional[SyringeConfig] = None) -> str:
    """Resolve the model NAME for (role, provider) WITHOUT building a client (no
    API key needed). Precedence: explicit model -> env(SYRINGE_<ROLE>_MODEL) ->
    config (only if it matches the provider) -> provider role default."""
    _ensure_builtins()
    if role not in VALID_ROLES:
        raise ValueError(f"unknown role {role!r} (expected one of {VALID_ROLES})")
    if provider not in _REGISTRY:
        raise ValueError(
            f"unknown LLM provider {provider!r}; registered: {sorted(_REGISTRY)}")
    config = config or SyringeConfig()
    env_key = f"SYRINGE_{role.upper()}_MODEL"
    return (
        model
        or os.getenv(env_key)
        or _config_model_for_role(role, config, provider)
        or _REGISTRY[provider].role_defaults[role]
    )


def create_llm(role: str = "reasoning", provider: Optional[str] = None,
               model: Optional[str] = None, config: Optional[SyringeConfig] = None,
               **kwargs) -> LLMInterface:
    """Build an LLM for ``role`` from the active provider.

    ``role`` ∈ {"summary","reasoning","agent"}. ``provider``/``model`` override
    env+config. Extra ``kwargs`` pass through to the provider builder
    (temperature, api_key, base_url, ...).

    The result is wrapped in ``TracingLLM`` so every prompt is captured — the
    wrapper is inert (a straight delegate) unless observability is on, and this
    is the one place that has to know about it, so no call site changes."""
    config = config or SyringeConfig()
    prov = resolve_provider(provider, config)
    resolved_model = resolve_model(role, prov, model=model, config=config)
    llm = _REGISTRY[prov].builder(model=resolved_model, **kwargs)
    from .tracing import TracingLLM
    return TracingLLM(llm, role=role, provider=prov)


_BUILTINS_LOADED = False


def _ensure_builtins() -> None:
    """Lazily register the built-in providers on first use (keeps optional deps
    lazy: importing the registry never imports openai/google/anthropic/hf)."""
    global _BUILTINS_LOADED
    if _BUILTINS_LOADED:
        return
    _BUILTINS_LOADED = True

    def _openai(model, **kw):
        from .openai import OpenAILLM
        return OpenAILLM(model=model, **kw)

    def _gemini(model, **kw):
        from .gemini import GeminiLLM
        return GeminiLLM(model=model, **kw)

    def _anthropic(model, **kw):
        from .anthropic import AnthropicLLM
        return AnthropicLLM(model=model, **kw)

    def _hf_api(model, **kw):
        from .huggingface import HuggingFaceAPILLM
        return HuggingFaceAPILLM(model=model, **kw)

    def _hf_local(model, **kw):
        from .huggingface import HuggingFaceLocalLLM
        return HuggingFaceLocalLLM(model=model, **kw)

    def _gguf(model, **kw):
        # ``model`` is a .gguf path or a bare filename resolved against the
        # gitignored models/ cache. One local model serves every role.
        from .gguf import GGUFLocalLLM
        from ..utils.model_cache import resolve_gguf_path
        return GGUFLocalLLM(model_path=resolve_gguf_path(model), model=model, **kw)

    register_provider("openai", _openai, {
        "summary": "gpt-5.4-nano",
        "reasoning": "gpt-5.4-mini",
        "agent": "gpt-5.4-mini",
    })
    register_provider("gemini", _gemini, {
        "summary": "gemini-3.1-flash-lite",
        "reasoning": "gemini-3.5-flash",
        "agent": "gemini-3.5-flash",
    })
    register_provider("anthropic", _anthropic, {
        "summary": "claude-haiku-4-5-20251001",
        "reasoning": "claude-sonnet-5",
        "agent": "claude-sonnet-5",
    })
    # HuggingFace: remote Inference API + self-hosted (transformers). Model names
    # are HF repo ids; override per-role via env/config since there's no single
    # canonical default.
    register_provider("huggingface", _hf_api, {
        "summary": "meta-llama/Llama-3.2-3B-Instruct",
        "reasoning": "meta-llama/Llama-3.1-8B-Instruct",
        "agent": "meta-llama/Llama-3.1-8B-Instruct",
    })
    register_provider("huggingface-local", _hf_local, {
        "summary": "meta-llama/Llama-3.2-3B-Instruct",
        "reasoning": "meta-llama/Llama-3.1-8B-Instruct",
        "agent": "meta-llama/Llama-3.1-8B-Instruct",
    })
    # Local GGUF via llama.cpp (Metal). ONE model (E4B) serves every role by
    # default: because GGUFLocalLLM caches instances by (path, n_ctx), a single
    # model file loads ONCE and is shared across summary/reasoning/agent — so the
    # memory footprint is one model (~5GB), not the ~8.5GB of loading E2B+E4B
    # separately. Override a role via SYRINGE_<ROLE>_MODEL (e.g. E2B for a faster
    # light tier if you have RAM headroom, or the 12B for max-quality answers).
    _E4B = "gemma-4-e4b-it-qat-q4_0.gguf"
    register_provider("gguf", _gguf, {
        "summary": _E4B,
        "reasoning": _E4B,
        "agent": _E4B,
    })
