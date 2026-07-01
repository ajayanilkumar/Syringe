"""PostgresGraphStore + PgVectorIndex against a REAL Postgres via
testcontainers. Skipped (not mocked) when Docker isn't available — a green run
here means real asyncpg I/O against a real server was exercised.

Event-loop discipline: asyncpg pools are bound to the event loop they were
created on, and these tests drive async code via ``asyncio.run`` (one fresh
loop per test, no pytest-asyncio config). So a store/pool must be created AND
closed inside the SAME ``asyncio.run`` as the test body — never shared across
tests via a fixture. Only the (cheap, loop-agnostic) DSN string is shared."""
from __future__ import annotations

import asyncio

import pytest

from .conftest import requires_docker
from .graph_store_contract import ALL_CHECKS

pytestmark = requires_docker

try:
    from testcontainers.postgres import PostgresContainer
except Exception:
    PostgresContainer = None


@pytest.fixture(scope="module")
def pg_dsn():
    if PostgresContainer is None:
        pytest.skip("testcontainers[postgres] not installed")
    # pgvector/pgvector image so the same container serves both the GraphStore
    # and PgVectorIndex tests (real `CREATE EXTENSION vector`).
    with PostgresContainer("pgvector/pgvector:pg16") as pg:
        yield (f"postgresql://{pg.username}:{pg.password}@"
               f"{pg.get_container_host_ip()}:{pg.get_exposed_port(5432)}/{pg.dbname}")


def run(coro):
    return asyncio.run(coro)


@pytest.mark.parametrize("check", ALL_CHECKS, ids=lambda f: f.__name__)
def test_postgres_graph_store_contract(pg_dsn, check):
    from syringe.storage.postgres import PostgresGraphStore

    async def body():
        store = PostgresGraphStore(dsn=pg_dsn)
        await store.ensure_schema()
        try:
            await check(store)
        finally:
            await store.close()

    run(body())


def test_postgres_ensure_schema_is_idempotent(pg_dsn):
    from syringe.storage.postgres import PostgresGraphStore

    async def body():
        store = PostgresGraphStore(dsn=pg_dsn)
        await store.ensure_schema()
        await store.ensure_schema()  # must not raise on second call
        await store.close()

    run(body())


# --- PgVectorIndex ---

def _fresh_index(pg_dsn):
    from syringe.storage.postgres import PgVectorIndex
    return PgVectorIndex(dsn=pg_dsn)


def test_pgvector_upsert_and_query_ranks_by_similarity(pg_dsn):
    async def body():
        idx = _fresh_index(pg_dsn)
        await idx.ensure_schema(dim=3)
        sid = "ses_pgvec_rank"
        await idx.delete_session(sid)
        await idx.upsert(sid, "1", "turn", [1.0, 0.0, 0.0])
        await idx.upsert(sid, "2", "turn", [0.0, 1.0, 0.0])
        await idx.upsert(sid, "3", "turn", [0.9, 0.1, 0.0])
        hits = await idx.query(sid, [1.0, 0.0, 0.0], top_k=2)
        assert [h.ref_id for h in hits] == ["1", "3"]
        assert hits[0].score > hits[1].score
        await idx.close()

    run(body())


def test_pgvector_scoped_by_session(pg_dsn):
    async def body():
        idx = _fresh_index(pg_dsn)
        await idx.ensure_schema(dim=3)
        await idx.delete_session("ses_pgvec_a")
        await idx.delete_session("ses_pgvec_b")
        await idx.upsert("ses_pgvec_a", "1", "turn", [1.0, 0.0, 0.0])
        await idx.upsert("ses_pgvec_b", "1", "turn", [0.0, 1.0, 0.0])
        hits = await idx.query("ses_pgvec_a", [1.0, 0.0, 0.0], top_k=5)
        assert len(hits) == 1 and hits[0].ref_id == "1"
        await idx.close()

    run(body())


def test_pgvector_kind_filter(pg_dsn):
    async def body():
        idx = _fresh_index(pg_dsn)
        await idx.ensure_schema(dim=3)
        sid = "ses_pgvec_kind"
        await idx.delete_session(sid)
        await idx.upsert(sid, "1", "turn", [1.0, 0.0, 0.0])
        await idx.upsert(sid, "clu_1", "cluster", [1.0, 0.0, 0.0])
        hits = await idx.query(sid, [1.0, 0.0, 0.0], top_k=5, kind="cluster")
        assert [h.kind for h in hits] == ["cluster"]
        await idx.close()

    run(body())


def test_pgvector_delete_and_delete_session(pg_dsn):
    async def body():
        idx = _fresh_index(pg_dsn)
        await idx.ensure_schema(dim=3)
        sid = "ses_pgvec_del"
        await idx.delete_session(sid)
        await idx.upsert(sid, "1", "turn", [1.0, 0.0, 0.0])
        await idx.upsert(sid, "2", "turn", [0.0, 1.0, 0.0])
        await idx.delete(sid, "1", "turn")
        hits = await idx.query(sid, [1.0, 0.0, 0.0], top_k=5)
        assert [h.ref_id for h in hits] == ["2"]
        await idx.delete_session(sid)
        assert await idx.query(sid, [1.0, 0.0, 0.0], top_k=5) == []
        await idx.close()

    run(body())
