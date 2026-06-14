"""Token counting helpers. Uses tiktoken when available, else a char estimate."""
from __future__ import annotations

from functools import lru_cache

_ENCODER = None
_TRIED = False


@lru_cache(maxsize=1)
def _get_encoder():
    global _ENCODER, _TRIED
    if _TRIED:
        return _ENCODER
    _TRIED = True
    try:
        import tiktoken

        _ENCODER = tiktoken.get_encoding("cl100k_base")
    except Exception:
        _ENCODER = None
    return _ENCODER


def count_tokens(text: str) -> int:
    if not text:
        return 0
    enc = _get_encoder()
    if enc is not None:
        return len(enc.encode(text))
    # Rough estimate: ~4 chars per token for English.
    return max(1, len(text) // 4)
