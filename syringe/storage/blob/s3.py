"""S3-compatible BlobStore (AWS S3, MinIO, Cloudflare R2, GCS S3-interop —
anything speaking the S3 API via a custom ``endpoint_url``).

Uses ``aioboto3`` (async wrapper over boto3; optional dependency, lazily
imported so importing ``syringe.storage`` never requires it). This is the
production-scale artifact tier: raw tool outputs (DataFrames, big JSON,
images) offloaded out of the hot path entirely, with only ``blob_ref`` +
``compact_repr`` staying on the ArtifactRecord.
"""
from __future__ import annotations

from typing import Optional
from uuid import uuid4

from ..interfaces import BlobStore


class S3BlobStore(BlobStore):
    """Construct with a bucket name; pass ``endpoint_url`` for S3-compatible
    non-AWS providers (MinIO, R2, etc.). Credentials resolve via the normal
    boto3 chain (env vars, ~/.aws/credentials, IAM role) unless explicitly
    passed.

    Object key scheme: ``{prefix}/{session_id}/{key}-{uuid}`` — mirrors
    LocalBlobStore's layout so the two are interchangeable in tests/migration.
    """

    def __init__(self, bucket: str, prefix: str = "syringe", region_name: Optional[str] = None,
                endpoint_url: Optional[str] = None, aws_access_key_id: Optional[str] = None,
                aws_secret_access_key: Optional[str] = None):
        self.bucket = bucket
        self.prefix = prefix.rstrip("/")
        self._session_kwargs = dict(region_name=region_name)
        self._client_kwargs = dict(
            endpoint_url=endpoint_url,
            aws_access_key_id=aws_access_key_id,
            aws_secret_access_key=aws_secret_access_key,
        )
        self._session = None

    def _get_session(self):
        if self._session is None:
            import aioboto3
            self._session = aioboto3.Session(**self._session_kwargs)
        return self._session

    def _object_key(self, session_id: str, key: str, suffix: str = "") -> str:
        safe_key = key.replace("/", "_")
        return f"{self.prefix}/{session_id}/{safe_key}{suffix}"

    async def put(self, session_id: str, key: str, data: bytes,
                  content_type: str = "application/octet-stream") -> str:
        object_key = self._object_key(session_id, key, f"-{uuid4().hex[:8]}")
        session = self._get_session()
        async with session.client("s3", **self._client_kwargs) as s3:
            await s3.put_object(Bucket=self.bucket, Key=object_key, Body=data,
                                ContentType=content_type)
        return f"s3://{self.bucket}/{object_key}"

    def _parse_ref(self, blob_ref: str):
        assert blob_ref.startswith("s3://"), f"not an s3 blob_ref: {blob_ref}"
        rest = blob_ref[len("s3://"):]
        bucket, _, object_key = rest.partition("/")
        return bucket, object_key

    async def get(self, blob_ref: str) -> Optional[bytes]:
        bucket, object_key = self._parse_ref(blob_ref)
        session = self._get_session()
        async with session.client("s3", **self._client_kwargs) as s3:
            try:
                resp = await s3.get_object(Bucket=bucket, Key=object_key)
            except s3.exceptions.NoSuchKey:
                return None
            async with resp["Body"] as stream:
                return await stream.read()

    async def delete(self, blob_ref: str) -> None:
        bucket, object_key = self._parse_ref(blob_ref)
        session = self._get_session()
        async with session.client("s3", **self._client_kwargs) as s3:
            await s3.delete_object(Bucket=bucket, Key=object_key)

    async def delete_session(self, session_id: str) -> None:
        session = self._get_session()
        prefix = f"{self.prefix}/{session_id}/"
        async with session.client("s3", **self._client_kwargs) as s3:
            paginator = s3.get_paginator("list_objects_v2")
            keys = []
            async for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
                keys.extend(o["Key"] for o in page.get("Contents", []))
            if keys:
                await s3.delete_objects(
                    Bucket=self.bucket,
                    Delete={"Objects": [{"Key": k} for k in keys]})
