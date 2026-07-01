"""LocalBlobStore (real filesystem, tmp_path) and S3BlobStore (real S3 API
surface via moto's mock server, not a hand-rolled fake) tests."""
from __future__ import annotations

import asyncio

import pytest

from .conftest import aiotest


# --- LocalBlobStore: real filesystem I/O ---

@aiotest
async def test_local_blob_store_roundtrip(tmp_path):
    from syringe.storage.blob import LocalBlobStore

    store = LocalBlobStore(root=str(tmp_path))
    ref = await store.put("ses_1", "art_1", b"hello world", content_type="text/plain")
    assert ref.startswith("file://")
    data = await store.get(ref)
    assert data == b"hello world"


@aiotest
async def test_local_blob_store_missing_returns_none(tmp_path):
    from syringe.storage.blob import LocalBlobStore
    store = LocalBlobStore(root=str(tmp_path))
    assert await store.get("file:///nonexistent/path.bin") is None


@aiotest
async def test_local_blob_store_delete(tmp_path):
    from syringe.storage.blob import LocalBlobStore
    store = LocalBlobStore(root=str(tmp_path))
    ref = await store.put("ses_1", "art_1", b"data")
    await store.delete(ref)
    assert await store.get(ref) is None


@aiotest
async def test_local_blob_store_delete_session_removes_all(tmp_path):
    from syringe.storage.blob import LocalBlobStore
    store = LocalBlobStore(root=str(tmp_path))
    ref_a1 = await store.put("ses_a", "art_1", b"a1")
    ref_a2 = await store.put("ses_a", "art_2", b"a2")
    ref_b = await store.put("ses_b", "art_1", b"b1")

    await store.delete_session("ses_a")

    assert await store.get(ref_a1) is None
    assert await store.get(ref_a2) is None
    assert await store.get(ref_b) == b"b1"  # other session untouched


@aiotest
async def test_local_blob_store_two_puts_same_key_dont_collide(tmp_path):
    """Large artifacts can be re-offloaded (e.g. a turn re-runs a tool); two
    puts under the same session/key must not silently overwrite each other's
    blob_ref (the uuid suffix guarantees uniqueness)."""
    from syringe.storage.blob import LocalBlobStore
    store = LocalBlobStore(root=str(tmp_path))
    ref1 = await store.put("ses_1", "art_1", b"version 1")
    ref2 = await store.put("ses_1", "art_1", b"version 2")
    assert ref1 != ref2
    assert await store.get(ref1) == b"version 1"
    assert await store.get(ref2) == b"version 2"


# --- S3BlobStore: real S3 API surface via moto's mock server ---

@pytest.fixture(scope="module")
def moto_s3_server():
    from moto.server import ThreadedMotoServer
    server = ThreadedMotoServer(port=0)
    server.start()
    host, port = server.get_host_and_port()
    yield f"http://{host}:{port}"
    server.stop()


@pytest.fixture
def s3_bucket(moto_s3_server):
    import boto3
    client = boto3.client(
        "s3", endpoint_url=moto_s3_server, region_name="us-east-1",
        aws_access_key_id="test", aws_secret_access_key="test")
    bucket = "syringe-test-bucket"
    client.create_bucket(Bucket=bucket)
    yield bucket, moto_s3_server


@aiotest
async def test_s3_blob_store_roundtrip(s3_bucket):
    from syringe.storage.blob import S3BlobStore
    bucket, endpoint = s3_bucket
    store = S3BlobStore(bucket=bucket, endpoint_url=endpoint,
                        aws_access_key_id="test", aws_secret_access_key="test")
    ref = await store.put("ses_1", "art_1", b"hello s3", content_type="text/plain")
    assert ref.startswith(f"s3://{bucket}/")
    data = await store.get(ref)
    assert data == b"hello s3"


@aiotest
async def test_s3_blob_store_missing_returns_none(s3_bucket):
    from syringe.storage.blob import S3BlobStore
    bucket, endpoint = s3_bucket
    store = S3BlobStore(bucket=bucket, endpoint_url=endpoint,
                        aws_access_key_id="test", aws_secret_access_key="test")
    assert await store.get(f"s3://{bucket}/nonexistent-key") is None


@aiotest
async def test_s3_blob_store_delete_session_removes_prefix(s3_bucket):
    from syringe.storage.blob import S3BlobStore
    bucket, endpoint = s3_bucket
    store = S3BlobStore(bucket=bucket, endpoint_url=endpoint,
                        aws_access_key_id="test", aws_secret_access_key="test")
    ref_a = await store.put("ses_a", "art_1", b"a-data")
    ref_b = await store.put("ses_b", "art_1", b"b-data")

    await store.delete_session("ses_a")

    assert await store.get(ref_a) is None
    assert await store.get(ref_b) == b"b-data"
