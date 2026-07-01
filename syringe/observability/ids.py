"""Stable, sortable IDs for the observability layer.

We use uuid4 hex (collision-free, no coordination) but expose short prefixes for
human-readable logs. IDs are prefixed by kind so a raw id is self-describing:
``ses_1a2b…`` (session), ``op_…`` (operation), ``spn_…`` (span)."""
from __future__ import annotations

from uuid import uuid4


def new_id(prefix: str = "") -> str:
    """A fresh unique id, optionally namespaced (e.g. ``new_id('op')`` ->
    ``op_9f3c1d…``). Prefixes make raw ids self-describing in logs."""
    h = uuid4().hex
    return f"{prefix}_{h}" if prefix else h


def short_id(full_id: str, n: int = 8) -> str:
    """A short, human-friendly form of an id for terse log lines. Keeps the
    prefix if present: ``op_9f3c1d2e…`` -> ``op_9f3c1d2e``."""
    if "_" in full_id:
        pref, _, rest = full_id.partition("_")
        return f"{pref}_{rest[:n]}"
    return full_id[:n]
