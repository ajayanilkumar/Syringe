"""Storage adapter interfaces: GraphStore, VectorIndex, BlobStore.

Design mirrors the existing ``EmbeddingModel``/``LLMInterface`` pattern in
Syringe (small ABC, one or two required abstract methods, injected as a
constructor arg with an in-memory default) — but split into THREE interfaces
rather than one monolithic "storage adapter", because the three access
patterns are genuinely different:

- ``GraphStore``: relational/KV CRUD over turns/artifacts/clusters/edges,
  scoped by session_id. Natural fit: Postgres (durable), Redis (hot cache).
- ``VectorIndex``: kNN search over turn/cluster embeddings, scoped by
  session_id. Natural fit: pgvector, or a dedicated vector DB.
- ``BlobStore``: large/arbitrary artifact payloads (raw_content) that don't
  belong inline in a relational row or a cache. Natural fit: local disk, S3.

All methods are ``async`` — production AI apps embedding Syringe are
overwhelmingly async (FastAPI, etc.), and real DB drivers for Postgres/Redis
are async-native (asyncpg, redis.asyncio). Every interface is scoped by
``session_id`` as the first argument (or embedded in the record) — this is the
existing, only tenant/partition key in Syringe (``Syringe.session_id``); no
adapter may introduce a global/unscoped namespace.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional

from .records import ArtifactRecord, ClusterRecord, EdgeRecord, TurnRecord, VectorHit


class GraphStore(ABC):
    """Durable/cache CRUD for turns, artifacts, clusters, and edges.

    Every read/write is scoped to one ``session_id``. Implementations MUST NOT
    leak data across sessions even if two sessions share a connection pool.
    """

    # -- turns --------------------------------------------------------- #
    @abstractmethod
    async def put_turn(self, record: TurnRecord) -> None: ...

    @abstractmethod
    async def get_turn(self, session_id: str, turn_id: int) -> Optional[TurnRecord]: ...

    @abstractmethod
    async def get_turns(self, session_id: str) -> List[TurnRecord]:
        """All turns for a session, in no particular guaranteed order
        (callers sort by turn_id if order matters)."""

    # -- artifacts ------------------------------------------------------- #
    @abstractmethod
    async def put_artifact(self, record: ArtifactRecord) -> None: ...

    @abstractmethod
    async def get_artifact(self, session_id: str, artifact_id: str) -> Optional[ArtifactRecord]: ...

    @abstractmethod
    async def get_artifacts(self, session_id: str) -> List[ArtifactRecord]: ...

    # -- clusters -------------------------------------------------------- #
    @abstractmethod
    async def put_cluster(self, record: ClusterRecord) -> None: ...

    @abstractmethod
    async def get_cluster(self, session_id: str, cluster_id: str) -> Optional[ClusterRecord]: ...

    @abstractmethod
    async def get_clusters(self, session_id: str) -> List[ClusterRecord]: ...

    # -- edges ------------------------------------------------------------ #
    @abstractmethod
    async def put_edge(self, record: EdgeRecord) -> None: ...

    @abstractmethod
    async def get_edges(self, session_id: str) -> List[EdgeRecord]: ...

    # -- session lifecycle -------------------------------------------------- #
    @abstractmethod
    async def delete_session(self, session_id: str) -> None:
        """Remove every turn/artifact/cluster/edge for a session. Used for
        TTL sweeps, GDPR deletes, or test teardown."""

    @abstractmethod
    async def list_sessions(self) -> List[str]:
        """Distinct session_ids known to this store. Enables multi-tenant
        housekeeping (expiry sweeps, admin listing) without a separate index."""

    async def close(self) -> None:
        """Release underlying connections/pools. No-op by default."""
        return None


class VectorIndex(ABC):
    """kNN search over turn/cluster embeddings, scoped by session_id.

    Deliberately separate from GraphStore: the read pattern (approximate/exact
    nearest-neighbor over a float vector) is different enough from row/hash
    CRUD that conflating them forces every relational backend to also be a
    vector database. A GraphStore backend and a VectorIndex backend can be
    mixed freely (e.g. Postgres for turns + a dedicated Qdrant index) as long
    as both are keyed by the same ``session_id``/``ref_id``.
    """

    @abstractmethod
    async def upsert(self, session_id: str, ref_id: str, kind: str,
                     embedding: List[float]) -> None:
        """Index (or re-index) one vector. ``kind`` is "turn" or "cluster";
        ``ref_id`` is the turn_id (str) or cluster_id this vector represents."""

    @abstractmethod
    async def query(self, session_id: str, embedding: List[float], top_k: int,
                    kind: Optional[str] = None) -> List[VectorHit]:
        """Nearest ``top_k`` vectors to ``embedding`` within one session,
        highest similarity first. ``kind`` filters to "turn" or "cluster";
        None searches both."""

    @abstractmethod
    async def delete(self, session_id: str, ref_id: str, kind: str) -> None: ...

    @abstractmethod
    async def delete_session(self, session_id: str) -> None: ...

    async def close(self) -> None:
        return None


class BlobStore(ABC):
    """Storage for large/arbitrary artifact payloads (``ArtifactNode.raw_content``).

    Kept separate from GraphStore because raw tool outputs (DataFrames, large
    JSON blobs, images) are the "cold" tier — read rarely, and often too big or
    too shapeless for a relational row or a cache value. ``put`` returns an
    opaque ``blob_ref`` string that the caller stores on the ArtifactRecord;
    ``get`` is the only way back to the original bytes.
    """

    @abstractmethod
    async def put(self, session_id: str, key: str, data: bytes,
                  content_type: str = "application/octet-stream") -> str:
        """Store ``data`` under a key scoped to ``session_id``; returns the
        opaque ``blob_ref`` to persist on the owning ArtifactRecord."""

    @abstractmethod
    async def get(self, blob_ref: str) -> Optional[bytes]: ...

    @abstractmethod
    async def delete(self, blob_ref: str) -> None: ...

    @abstractmethod
    async def delete_session(self, session_id: str) -> None:
        """Remove every blob written under this session_id."""

    async def close(self) -> None:
        return None
