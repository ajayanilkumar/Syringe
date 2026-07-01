"""Pluggable persistence for Syringe: GraphStore / VectorIndex / BlobStore.

This module is standalone — it does NOT modify or get called by
``syringe.core.graph.SessionGraph`` today. SessionGraph still keeps turns/
artifacts/clusters in plain in-memory dicts, exactly as before. This is a new
capability sitting alongside the current in-memory engine: the interfaces and
backends below let a caller durably persist/cache/index a session's data
independently, and are the basis for wiring real persistence into SessionGraph
in a later pass once reviewed.

Three interfaces, mirroring the existing ``EmbeddingModel``/``LLMInterface``
adapter pattern (small ABC, injected explicitly, offline in-memory default):

    GraphStore  — turns/artifacts/clusters/edges CRUD, keyed by session_id.
                  InMemoryGraphStore (default) | PostgresGraphStore | RedisGraphStore
    VectorIndex — kNN search over turn/cluster embeddings, keyed by session_id.
                  InMemoryVectorIndex (default) | PgVectorIndex
    BlobStore   — large/arbitrary artifact payloads (raw_content offload).
                  InMemoryBlobStore (default) | LocalBlobStore | S3BlobStore

Heavy backends (Postgres, Redis, S3) are imported lazily via module
``__getattr__`` so importing ``syringe.storage`` never requires asyncpg/
redis/aioboto3/pgvector to be installed — same convention as
``syringe.llm``/``syringe.embeddings``.
"""
from .interfaces import BlobStore, GraphStore, VectorIndex
from .memory import InMemoryBlobStore, InMemoryGraphStore, InMemoryVectorIndex
from .records import (
    ArtifactRecord,
    ClusterRecord,
    EdgeRecord,
    MessageDTO,
    ToolCallRecordDTO,
    TurnRecord,
    VectorHit,
)

__all__ = [
    "GraphStore",
    "VectorIndex",
    "BlobStore",
    "InMemoryGraphStore",
    "InMemoryVectorIndex",
    "InMemoryBlobStore",
    "TurnRecord",
    "ArtifactRecord",
    "ClusterRecord",
    "EdgeRecord",
    "ToolCallRecordDTO",
    "MessageDTO",
    "VectorHit",
    "PostgresGraphStore",
    "PgVectorIndex",
    "RedisGraphStore",
    "LocalBlobStore",
    "S3BlobStore",
]


def __getattr__(name):
    if name == "PostgresGraphStore":
        from .postgres import PostgresGraphStore
        return PostgresGraphStore
    if name == "PgVectorIndex":
        from .postgres import PgVectorIndex
        return PgVectorIndex
    if name == "RedisGraphStore":
        from .redis_backend import RedisGraphStore
        return RedisGraphStore
    if name == "LocalBlobStore":
        from .blob import LocalBlobStore
        return LocalBlobStore
    if name == "S3BlobStore":
        from .blob import S3BlobStore
        return S3BlobStore
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
