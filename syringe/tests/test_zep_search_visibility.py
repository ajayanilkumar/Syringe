"""ZepGraphitiMemory.context(): a real search failure must be visible, not
indistinguishable from a genuinely empty graph.

Regression for a measurement-correctness bug found while auditing the CORAL
FrameworkQuery smoke: _search_async had `except Exception: pass` around both
the edge and node searches, and context() had another bare `except: return
""` around the whole thing. A broken Kuzu query and "nothing relevant yet"
produced the exact same empty string — so a recall@k=0 result couldn't be
trusted as "the framework retrieved nothing" vs. "the connector is broken."
These tests exercise _search_async/context() directly against a stubbed
Graphiti client — no network, no Kuzu, no API key.
"""
import asyncio
import warnings

import pytest

from syringe.eval.memory_baselines import ZepGraphitiMemory


def _mem() -> ZepGraphitiMemory:
    m = ZepGraphitiMemory.__new__(ZepGraphitiMemory)  # skip __init__ (no client build)
    m._top_k = 5
    m._ready = True   # short-circuits _ensure_ready()
    return m


class _FakeEdge:
    def __init__(self, fact): self.fact = fact


class _FakeNode:
    def __init__(self, name, summary=""): self.name, self.summary = name, summary


class _Result:
    def __init__(self, edges=None, nodes=None):
        self.edges, self.nodes = edges or [], nodes or []


def test_genuine_empty_graph_is_silent():
    """Both searches succeed and return nothing -> empty string, NO warning."""
    m = _mem()

    async def _search_(query, config):
        return _Result()  # no edges, no nodes -> legitimately empty
    m._graphiti = type("G", (), {"search_": staticmethod(_search_)})()

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = asyncio.run(m._search_async("anything"))
    assert out == ""
    assert not [x for x in w if "ZepGraphitiMemory" in str(x.message)]
    assert m.last_search_errors == []


def test_both_searches_failing_warns_and_returns_empty():
    """Both search calls raise -> still returns "" (never crashes the sweep)
    but now WARNS, and records the errors for post-hoc diagnosis."""
    m = _mem()

    async def _search_(query, config):
        raise RuntimeError("Binder exception: Table Entity does not exist.")
    m._graphiti = type("G", (), {"search_": staticmethod(_search_)})()

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = asyncio.run(m._search_async("anything"))
    assert out == ""
    matches = [x for x in w if "ZepGraphitiMemory" in str(x.message)]
    assert len(matches) == 1
    assert "edge search" in str(matches[0].message)
    assert "node search" in str(matches[0].message)
    assert len(m.last_search_errors) == 2


def test_one_search_failing_other_succeeding_is_silent():
    """Edge search crashes but node search returns real hits -> the crash is
    recorded but does NOT warn (partial success isn't evidence of a broken
    run — only "found nothing AND errored" should raise a flag)."""
    m = _mem()
    calls = {"n": 0}

    async def _search_(query, config):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("edge index down")
        return _Result(nodes=[_FakeNode("Alice", "lives in Paris")])
    m._graphiti = type("G", (), {"search_": staticmethod(_search_)})()

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = asyncio.run(m._search_async("anything"))
    assert "Alice" in out
    assert not [x for x in w if "ZepGraphitiMemory" in str(x.message)]
    assert m.last_search_errors == ["edge search: RuntimeError: edge index down"]


def test_context_crash_before_search_warns():
    """context()'s outer guard: a crash in _ensure_ready()/the async bridge
    (before _search_async's own try/excepts even run) must also warn, not
    silently degrade to empty."""
    m = _mem()

    def _run(coro):
        coro.close()
        raise RuntimeError("event loop bridge failed")
    m._run = _run

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = m.context(query="anything")
    assert out == ""
    matches = [x for x in w if "ZepGraphitiMemory" in str(x.message)]
    assert len(matches) == 1 and "crashed" in str(matches[0].message)
