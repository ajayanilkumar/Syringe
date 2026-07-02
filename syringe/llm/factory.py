"""Two-tier cascade LLM factory — thin, backward-compatible wrappers over the
provider registry (``syringe.llm.registry``).

``make_summary_llm`` / ``make_reasoning_llm`` are the convenience entry points
for the cascade tiers; they delegate to ``create_llm(role=...)`` so provider
selection (openai/gemini/anthropic/huggingface) is governed centrally by the
registry — one string (``SYRINGE_LLM_PROVIDER`` / ``config.llm_provider``)
switches everything.

For the benchmark AGENT model, call ``create_llm(role="agent")`` directly.
"""
from __future__ import annotations

from typing import Optional

from ..core.config import SyringeConfig
from .base import LLMInterface
from .registry import create_llm


def make_summary_llm(config: Optional[SyringeConfig] = None,
                     provider: Optional[str] = None,
                     model: Optional[str] = None, **kwargs) -> LLMInterface:
    """Light-tier LLM (turn/cluster summaries + cheap cascade decisions)."""
    return create_llm(role="summary", provider=provider, model=model,
                      config=config, **kwargs)


def make_reasoning_llm(config: Optional[SyringeConfig] = None,
                       provider: Optional[str] = None,
                       model: Optional[str] = None, **kwargs) -> LLMInterface:
    """Reasoning-tier LLM (turn selection + artifact fragmenting)."""
    return create_llm(role="reasoning", provider=provider, model=model,
                      config=config, **kwargs)


def make_agent_llm(config: Optional[SyringeConfig] = None,
                   provider: Optional[str] = None,
                   model: Optional[str] = None, **kwargs) -> LLMInterface:
    """Benchmark AGENT model (code-gen / answer LLM), same provider switch."""
    return create_llm(role="agent", provider=provider, model=model,
                      config=config, **kwargs)


def make_tier_llms(config: Optional[SyringeConfig] = None,
                   provider: Optional[str] = None, **kwargs):
    """Convenience: ``(summary_llm, reasoning_llm)`` for the two-tier cascade."""
    return (make_summary_llm(config, provider, **kwargs),
            make_reasoning_llm(config, provider, **kwargs))
