"""pgvector-backed VectorIndex.

Chosen over a dedicated vector DB (Pinecone/Qdrant/Weaviate) as the first
vector-store adapter because it needs no new infrastructure beyond the
Postgres instance the GraphStore already requires — one fewer service to run
for a team getting started. The interface (VectorIndex) is backend-agnostic,
so a QdrantVectorIndex/PineconeVectorIndex can be added later as a drop-in
swap without touching call sites.

Requires the ``pgvector`` Postgres extension (``CREATE EXTENSION vector``,
done in ``ensure_schema()``) and the ``pgvector`` Python package (registers
the asyncpg codec for the ``vector`` type).
"""
from __future__ import annotations

from typing import List, Optional

from ..interfaces import VectorIndex
from ..records import VectorHit


class PgVectorIndex(VectorIndex):
    """Cosine-similarity kNN via pgvector's ``<=>`` operator (cosine distance;
    we report ``1 - distance`` as the similarity score to match the
    higher-is-closer convention of ``VectorHit.score``).

    Construct with a DSN or an existing pool; call ``await ensure_schema()``
    once with the embedding dimensionality your ``EmbeddingModel`` produces
    (pgvector columns are fixed-dimension)."""

    def __init__(self, dsn: Optional[str] = None, pool: Optional["object"] = None,
                min_size: int = 1, max_size: int = 10):
        if dsn is None and pool is None:
            raise ValueError("PgVectorIndex needs dsn= or an existing pool=")
        self._dsn = dsn
        self._pool = pool
        self._min_size = min_size
        self._max_size = max_size
        self._dim: Optional[int] = None

    async def _get_pool(self):
        if self._pool is None:
            import asyncpg
            from pgvector.asyncpg import register_vector

            # register_vector introspects the ``vector`` type, which only
            # exists once ``CREATE EXTENSION vector`` has run. The pool's per-
            # connection init therefore REQUIRES the extension to already be
            # present — ensure_schema() creates it on a raw connection first
            # (see below), so by the time we build the codec-enabled pool the
            # type resolves. If a caller skipped ensure_schema(), we create the
            # extension here too, defensively, before opening the pool.
            await self._ensure_extension()

            async def _init(conn):
                await register_vector(conn)

            self._pool = await asyncpg.create_pool(
                self._dsn, min_size=self._min_size, max_size=self._max_size,
                init=_init)
        return self._pool

    async def _ensure_extension(self) -> None:
        """Create the pgvector extension on a one-off raw connection (no vector
        codec registered) — must happen before any codec-enabled pool is
        built, since the codec introspects the ``vector`` type."""
        import asyncpg
        conn = await asyncpg.connect(self._dsn)
        try:
            await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        finally:
            await conn.close()

    async def ensure_schema(self, dim: int) -> None:
        """Create the pgvector extension + index table for embeddings of
        dimension ``dim`` (must match your EmbeddingModel's output size — e.g.
        3072 for gemini-embedding-001; verify against your actual model, since
        Syringe does not enforce a fixed dimension itself). Idempotent."""
        self._dim = dim
        pool = await self._get_pool()  # _get_pool() creates the extension first
        async with pool.acquire() as conn:
            await conn.execute(f"""
                CREATE TABLE IF NOT EXISTS syringe_vectors (
                    session_id TEXT NOT NULL,
                    kind       TEXT NOT NULL,
                    ref_id     TEXT NOT NULL,
                    embedding  vector({dim}) NOT NULL,
                    PRIMARY KEY (session_id, kind, ref_id)
                )
            """)
            await conn.execute(
                "CREATE INDEX IF NOT EXISTS ix_syringe_vectors_session "
                "ON syringe_vectors (session_id)")
            # IVFFlat needs data present to train well; HNSW (pgvector>=0.5)
            # doesn't need pre-training and is a better default for
            # incrementally-growing session data. Skip if unsupported.
            try:
                await conn.execute(
                    "CREATE INDEX IF NOT EXISTS ix_syringe_vectors_hnsw "
                    "ON syringe_vectors USING hnsw (embedding vector_cosine_ops)")
            except Exception:
                pass  # older pgvector without HNSW support; brute scan still correct

    async def upsert(self, session_id: str, ref_id: str, kind: str,
                     embedding: List[float]) -> None:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO syringe_vectors (session_id, kind, ref_id, embedding)
                VALUES ($1,$2,$3,$4)
                ON CONFLICT (session_id, kind, ref_id) DO UPDATE SET embedding=$4
                """,
                session_id, kind, ref_id, embedding,
            )

    async def query(self, session_id: str, embedding: List[float], top_k: int,
                    kind: Optional[str] = None) -> List[VectorHit]:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            if kind is None:
                rows = await conn.fetch(
                    """
                    SELECT ref_id, kind, 1 - (embedding <=> $1) AS score
                    FROM syringe_vectors WHERE session_id=$2
                    ORDER BY embedding <=> $1 LIMIT $3
                    """,
                    embedding, session_id, top_k,
                )
            else:
                rows = await conn.fetch(
                    """
                    SELECT ref_id, kind, 1 - (embedding <=> $1) AS score
                    FROM syringe_vectors WHERE session_id=$2 AND kind=$3
                    ORDER BY embedding <=> $1 LIMIT $4
                    """,
                    embedding, session_id, kind, top_k,
                )
        return [VectorHit(ref_id=r["ref_id"], score=float(r["score"]), kind=r["kind"])
                for r in rows]

    async def delete(self, session_id: str, ref_id: str, kind: str) -> None:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                "DELETE FROM syringe_vectors WHERE session_id=$1 AND kind=$2 AND ref_id=$3",
                session_id, kind, ref_id)

    async def delete_session(self, session_id: str) -> None:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                "DELETE FROM syringe_vectors WHERE session_id=$1", session_id)

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None
