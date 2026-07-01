"""InMemory backend: runs the full GraphStore/VectorIndex/BlobStore contract
with no external dependency, and is the reference behavior other backends are
checked against."""
from __future__ import annotations

import pytest

from syringe.storage.memory import InMemoryBlobStore, InMemoryGraphStore, InMemoryVectorIndex

from .conftest import aiotest
from .graph_store_contract import ALL_CHECKS


@pytest.mark.parametrize("check", ALL_CHECKS, ids=lambda f: f.__name__)
def test_inmemory_graph_store_contract(check):
    store = InMemoryGraphStore()
    aiotest(check)(store)


@aiotest
async def test_inmemory_vector_index_query_ranks_by_similarity():
    idx = InMemoryVectorIndex()
    sid = "ses_vec"
    await idx.upsert(sid, "1", "turn", [1.0, 0.0, 0.0])
    await idx.upsert(sid, "2", "turn", [0.0, 1.0, 0.0])
    await idx.upsert(sid, "3", "turn", [0.9, 0.1, 0.0])

    hits = await idx.query(sid, [1.0, 0.0, 0.0], top_k=2)
    assert [h.ref_id for h in hits] == ["1", "3"]
    assert hits[0].score > hits[1].score


@aiotest
async def test_inmemory_vector_index_scoped_by_session():
    idx = InMemoryVectorIndex()
    await idx.upsert("ses_a", "1", "turn", [1.0, 0.0])
    await idx.upsert("ses_b", "1", "turn", [0.0, 1.0])
    hits_a = await idx.query("ses_a", [1.0, 0.0], top_k=5)
    assert len(hits_a) == 1 and hits_a[0].ref_id == "1"


@aiotest
async def test_inmemory_vector_index_kind_filter():
    idx = InMemoryVectorIndex()
    sid = "ses_kind"
    await idx.upsert(sid, "1", "turn", [1.0, 0.0])
    await idx.upsert(sid, "clu_1", "cluster", [1.0, 0.0])
    turns_only = await idx.query(sid, [1.0, 0.0], top_k=5, kind="turn")
    assert [h.kind for h in turns_only] == ["turn"]


@aiotest
async def test_inmemory_vector_index_delete():
    idx = InMemoryVectorIndex()
    sid = "ses_del"
    await idx.upsert(sid, "1", "turn", [1.0, 0.0])
    await idx.delete(sid, "1", "turn")
    assert await idx.query(sid, [1.0, 0.0], top_k=5) == []


@aiotest
async def test_inmemory_vector_index_delete_session():
    idx = InMemoryVectorIndex()
    await idx.upsert("ses_a", "1", "turn", [1.0, 0.0])
    await idx.upsert("ses_b", "1", "turn", [1.0, 0.0])
    await idx.delete_session("ses_a")
    assert await idx.query("ses_a", [1.0, 0.0], top_k=5) == []
    assert len(await idx.query("ses_b", [1.0, 0.0], top_k=5)) == 1


@aiotest
async def test_inmemory_blob_store_roundtrip():
    blobs = InMemoryBlobStore()
    ref = await blobs.put("ses_1", "art_1", b"hello world", content_type="text/plain")
    assert ref
    data = await blobs.get(ref)
    assert data == b"hello world"


@aiotest
async def test_inmemory_blob_store_missing_returns_none():
    blobs = InMemoryBlobStore()
    assert await blobs.get("mem://nonexistent/key#1") is None


@aiotest
async def test_inmemory_blob_store_delete_session():
    blobs = InMemoryBlobStore()
    ref_a = await blobs.put("ses_a", "k", b"data_a")
    ref_b = await blobs.put("ses_b", "k", b"data_b")
    await blobs.delete_session("ses_a")
    assert await blobs.get(ref_a) is None
    assert await blobs.get(ref_b) == b"data_b"
