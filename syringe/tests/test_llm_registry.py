"""Tests for the LLM provider registry — the one-string provider switch that
governs cascade tiers AND agent models across the whole system.

Resolution logic is tested via ``resolve_provider``/``resolve_model`` (which
resolve names WITHOUT building a client, so no API keys are needed). Actual
construction (``create_llm``) is tested through a registered dummy provider and
the error paths.
"""
import os

import pytest

from syringe.core.config import SyringeConfig
from syringe.llm import (create_llm, register_provider, registered_providers,
                         resolve_model, resolve_provider)
from syringe.llm.base import LLMInterface
from syringe.llm.tracing import unwrap


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch):
    for k in ("SYRINGE_LLM_PROVIDER", "SYRINGE_SUMMARY_MODEL",
              "SYRINGE_REASONING_MODEL", "SYRINGE_AGENT_MODEL"):
        monkeypatch.delenv(k, raising=False)
    yield


# --- registry contents ---

def test_builtin_providers_registered():
    provs = registered_providers()
    for p in ("openai", "gemini", "anthropic", "huggingface", "huggingface-local"):
        assert p in provs


def test_default_provider_is_openai():
    assert resolve_provider() == "openai"


# --- provider resolution (no client build) ---

def test_env_switches_provider(monkeypatch):
    monkeypatch.setenv("SYRINGE_LLM_PROVIDER", "gemini")
    assert resolve_provider() == "gemini"


def test_config_switches_provider():
    assert resolve_provider(config=SyringeConfig(llm_provider="anthropic")) == "anthropic"


def test_explicit_provider_beats_env(monkeypatch):
    monkeypatch.setenv("SYRINGE_LLM_PROVIDER", "gemini")
    assert resolve_provider("openai") == "openai"


# --- model resolution per role/provider (no client build) ---

def test_openai_role_defaults():
    assert resolve_model("summary", "openai") == "gpt-5.4-nano"
    assert resolve_model("reasoning", "openai") == "gpt-5.4-mini"
    assert resolve_model("agent", "openai") == "gpt-5.4-mini"


def test_switching_provider_uses_target_role_defaults():
    """The core fix: OpenAI-specific config model names must NOT carry into
    another provider — each provider uses its own role defaults."""
    assert resolve_model("summary", "gemini") == "gemini-3.1-flash-lite"
    assert resolve_model("reasoning", "gemini") == "gemini-3.5-flash"
    assert resolve_model("reasoning", "anthropic") == "claude-sonnet-5"


def test_explicit_model_overrides_all():
    assert resolve_model("summary", "openai", model="custom") == "custom"


def test_per_role_env_model_override(monkeypatch):
    monkeypatch.setenv("SYRINGE_REASONING_MODEL", "gpt-5.4-nano")
    assert resolve_model("reasoning", "openai") == "gpt-5.4-nano"


def test_config_model_only_applies_to_matching_provider():
    cfg = SyringeConfig(llm_provider="openai", summary_model="gpt-5.4-nano")
    # matching provider -> config model wins over provider default
    assert resolve_model("summary", "openai", config=cfg) == "gpt-5.4-nano"
    # non-matching provider -> falls through to that provider's default
    assert resolve_model("summary", "gemini", config=cfg) == "gemini-3.1-flash-lite"


# --- errors ---

def test_unknown_provider_raises():
    with pytest.raises(ValueError):
        resolve_model("summary", "does-not-exist")


def test_unknown_role_raises():
    with pytest.raises(ValueError):
        resolve_model("bogus", "openai")


def test_create_llm_unknown_provider_raises():
    with pytest.raises(ValueError):
        create_llm(role="summary", provider="does-not-exist")


# --- custom provider onboarding (the extension path) ---

def test_register_and_build_custom_provider():
    class _DummyLLM(LLMInterface):
        def __init__(self, model, **kw):
            self.model = model
            self.kw = kw

        def generate(self, prompt, max_tokens=256):
            return "dummy"

    register_provider("dummy", lambda model, **kw: _DummyLLM(model, **kw),
                      {"summary": "d-small", "reasoning": "d-big", "agent": "d-big"})
    # resolves + builds via the one entry point. create_llm wraps the client in
    # TracingLLM (prompt capture) — attributes pass through, so only the
    # isinstance check needs the unwrap.
    llm = create_llm(role="reasoning", provider="dummy", temperature=0.5)
    assert isinstance(unwrap(llm), _DummyLLM)
    assert llm.model == "d-big"
    assert llm.kw.get("temperature") == 0.5
    # and switchable by string like any built-in
    assert resolve_model("summary", "dummy") == "d-small"


def test_register_provider_requires_all_roles():
    with pytest.raises(ValueError):
        register_provider("incomplete", lambda model, **kw: None, {"summary": "x"})
