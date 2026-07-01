"""Fixtures for storage backend tests.

Real Postgres/Redis backends are exercised via testcontainers when Docker is
available; otherwise those tests are skipped (not faked) so a green run always
means real I/O was verified, never mocked. In-memory backends always run.
"""
from __future__ import annotations

import asyncio
import functools

import pytest


def aiotest(fn):
    """Run an async test function to completion without requiring the
    pytest-asyncio plugin/config. Keeps this test package self-contained."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return asyncio.run(fn(*args, **kwargs))
    return wrapper


def _docker_available() -> bool:
    try:
        import docker
        docker.from_env().ping()
        return True
    except Exception:
        return False


HAS_DOCKER = _docker_available()

requires_docker = pytest.mark.skipif(not HAS_DOCKER, reason="Docker daemon not available")
