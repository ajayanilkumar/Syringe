"""Locate locally-cached model files (the gitignored ``models/`` dir).

Keeps a single source of truth for where downloaded weights live so the LLM
providers, embedding models, and the download script all agree.
"""
from __future__ import annotations

import os
from pathlib import Path


def models_dir() -> Path:
    """The local model cache directory. Override with ``SYRINGE_MODELS_DIR``;
    defaults to ``<repo-root>/models``."""
    env = os.getenv("SYRINGE_MODELS_DIR")
    if env:
        return Path(env)
    # repo root = three levels up from this file (syringe/utils/model_cache.py)
    return Path(__file__).resolve().parents[2] / "models"


def resolve_gguf_path(name_or_path: str) -> str:
    """Resolve a GGUF model reference to an absolute path.

    Absolute/existing paths pass through; a bare filename is looked up in the
    models cache. Raises a clear error (pointing at the download script) if the
    file isn't present, rather than a cryptic llama.cpp load failure."""
    p = Path(name_or_path)
    if p.is_absolute() or p.exists():
        return str(p)
    cached = models_dir() / name_or_path
    if cached.exists():
        return str(cached)
    raise FileNotFoundError(
        f"GGUF model {name_or_path!r} not found in {models_dir()}. "
        f"Download it first:  python scripts/download_local_models.py")
