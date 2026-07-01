"""RedisGraphStore against a REAL Redis via testcontainers. Skipped (not
mocked) when Docker isn't available.

Same event-loop discipline as the Postgres tests: the redis.asyncio client is
bound to its creation loop, so each test creates + closes its own store inside
one ``asyncio.run``; only the loop-agnostic URL is shared."""
from __future__ import annotations

import asyncio

import pytest

from .conftest import requires_docker
from .graph_store_contract import ALL_CHECKS, _turn

pytestmark = requires_docker

try:
    from testcontainers.redis import RedisContainer
except Exception:
    RedisContainer = None


@pytest.fixture(scope="module")
def redis_url():
    if RedisContainer is None:
        pytest.skip("testcontainers[redis] not installed")
    with RedisContainer() as rc:
        yield f"redis://{rc.get_container_host_ip()}:{rc.get_exposed_port(6379)}/0"


def run(coro):
    return asyncio.run(coro)


@pytest.mark.parametrize("check", ALL_CHECKS, ids=lambda f: f.__name__)
def test_redis_graph_store_contract(redis_url, check):
    from syringe.storage.redis_backend import RedisGraphStore

    async def body():
        store = RedisGraphStore(url=redis_url, ttl_seconds=None)
        try:
            await check(store)
        finally:
            await store.close()

    run(body())


def test_redis_ttl_expires_idle_session(redis_url):
    from syringe.storage.redis_backend import RedisGraphStore

    async def body():
        store = RedisGraphStore(url=redis_url, ttl_seconds=1)
        sid = "ses_redis_ttl"
        await store.put_turn(_turn(sid, 1))
        assert await store.get_turn(sid, 1) is not None
        await asyncio.sleep(1.5)
        assert await store.get_turn(sid, 1) is None  # expired out on its own
        await store.close()

    run(body())


def test_redis_no_ttl_persists(redis_url):
    from syringe.storage.redis_backend import RedisGraphStore

    async def body():
        store = RedisGraphStore(url=redis_url, ttl_seconds=None)
        sid = "ses_redis_no_ttl"
        await store.put_turn(_turn(sid, 1))
        await asyncio.sleep(0.2)
        assert await store.get_turn(sid, 1) is not None
        await store.close()

    run(body())
