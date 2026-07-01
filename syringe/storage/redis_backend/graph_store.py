"""Redis-backed GraphStore — the hot-path / working-memory cache tier.

Intended use: fronting a durable PostgresGraphStore for the ACTIVE session
(the one being drawn/injected against right now), with a TTL so idle sessions
naturally expire out of Redis without an explicit sweep — durability lives in
Postgres, Redis is disposable. A ``CachedGraphStore`` composing the two
(read-through/write-through) is a natural follow-up once this is wired into
SessionGraph; this module intentionally stays a plain, storable-on-its-own
GraphStore so it's independently useful (e.g. Redis-only for short-lived,
non-durable sessions like chat widgets).

Keying scheme (all keys namespaced under ``syringe:{session_id}:...`` so
``delete_session`` is a single SCAN+DEL sweep and no other session's keys can
collide):

    syringe:{sid}:turn:{turn_id}       -> JSON TurnRecord string
    syringe:{sid}:turns                -> SET of turn_id (as str)
    syringe:{sid}:artifact:{aid}       -> JSON ArtifactRecord string
    syringe:{sid}:artifacts            -> SET of artifact_id
    syringe:{sid}:cluster:{cid}        -> JSON ClusterRecord string
    syringe:{sid}:clusters             -> SET of cluster_id
    syringe:{sid}:edges                -> LIST of JSON EdgeRecord strings
    syringe:sessions                   -> SET of session_id (global index)

Requires ``redis`` (the ``redis.asyncio`` client; optional dependency, lazily
imported).
"""
from __future__ import annotations

from typing import List, Optional

from ..codec import (
    artifact_from_json, cluster_from_json, edge_from_json, to_json, turn_from_json,
)
from ..interfaces import GraphStore
from ..records import ArtifactRecord, ClusterRecord, EdgeRecord, TurnRecord

_SESSIONS_KEY = "syringe:sessions"


def _ns(session_id: str, *parts: str) -> str:
    return ":".join(("syringe", session_id, *parts))


class RedisGraphStore(GraphStore):
    """``redis.asyncio``-backed GraphStore.

    ``ttl_seconds``: if set, every write refreshes an expiry on the session's
    keys (sliding TTL) — an idle session's cache entries disappear on their
    own. ``None`` (default) means no expiry, i.e. Redis is used as a plain
    durable-ish store (fine for dev/single-node; use PostgresGraphStore for
    real durability guarantees).
    """

    def __init__(self, url: Optional[str] = None, client: Optional["object"] = None,
                ttl_seconds: Optional[int] = 3600):
        if url is None and client is None:
            raise ValueError("RedisGraphStore needs url= or an existing client=")
        self._url = url
        self._client = client
        self.ttl_seconds = ttl_seconds

    def _get_client(self):
        if self._client is None:
            import redis.asyncio as redis
            self._client = redis.from_url(self._url, decode_responses=True)
        return self._client

    async def _touch(self, r, *keys: str) -> None:
        if self.ttl_seconds is None:
            return
        pipe = r.pipeline()
        for k in keys:
            pipe.expire(k, self.ttl_seconds)
        await pipe.execute()

    # -- turns -------------------------------------------------------------- #
    async def put_turn(self, record: TurnRecord) -> None:
        r = self._get_client()
        key = _ns(record.session_id, "turn", str(record.turn_id))
        set_key = _ns(record.session_id, "turns")
        pipe = r.pipeline()
        pipe.set(key, to_json(record))
        pipe.sadd(set_key, record.turn_id)
        pipe.sadd(_SESSIONS_KEY, record.session_id)
        await pipe.execute()
        await self._touch(r, key, set_key)

    async def get_turn(self, session_id: str, turn_id: int) -> Optional[TurnRecord]:
        r = self._get_client()
        raw = await r.get(_ns(session_id, "turn", str(turn_id)))
        return turn_from_json(raw) if raw else None

    async def get_turns(self, session_id: str) -> List[TurnRecord]:
        r = self._get_client()
        ids = await r.smembers(_ns(session_id, "turns"))
        if not ids:
            return []
        keys = [_ns(session_id, "turn", str(tid)) for tid in ids]
        raws = await r.mget(keys)
        return [turn_from_json(v) for v in raws if v]

    # -- artifacts ------------------------------------------------------------ #
    async def put_artifact(self, record: ArtifactRecord) -> None:
        r = self._get_client()
        key = _ns(record.session_id, "artifact", record.artifact_id)
        set_key = _ns(record.session_id, "artifacts")
        pipe = r.pipeline()
        pipe.set(key, to_json(record))
        pipe.sadd(set_key, record.artifact_id)
        pipe.sadd(_SESSIONS_KEY, record.session_id)
        await pipe.execute()
        await self._touch(r, key, set_key)

    async def get_artifact(self, session_id: str, artifact_id: str) -> Optional[ArtifactRecord]:
        r = self._get_client()
        raw = await r.get(_ns(session_id, "artifact", artifact_id))
        return artifact_from_json(raw) if raw else None

    async def get_artifacts(self, session_id: str) -> List[ArtifactRecord]:
        r = self._get_client()
        ids = await r.smembers(_ns(session_id, "artifacts"))
        if not ids:
            return []
        keys = [_ns(session_id, "artifact", aid) for aid in ids]
        raws = await r.mget(keys)
        return [artifact_from_json(v) for v in raws if v]

    # -- clusters --------------------------------------------------------------- #
    async def put_cluster(self, record: ClusterRecord) -> None:
        r = self._get_client()
        key = _ns(record.session_id, "cluster", record.cluster_id)
        set_key = _ns(record.session_id, "clusters")
        pipe = r.pipeline()
        pipe.set(key, to_json(record))
        pipe.sadd(set_key, record.cluster_id)
        pipe.sadd(_SESSIONS_KEY, record.session_id)
        await pipe.execute()
        await self._touch(r, key, set_key)

    async def get_cluster(self, session_id: str, cluster_id: str) -> Optional[ClusterRecord]:
        r = self._get_client()
        raw = await r.get(_ns(session_id, "cluster", cluster_id))
        return cluster_from_json(raw) if raw else None

    async def get_clusters(self, session_id: str) -> List[ClusterRecord]:
        r = self._get_client()
        ids = await r.smembers(_ns(session_id, "clusters"))
        if not ids:
            return []
        keys = [_ns(session_id, "cluster", cid) for cid in ids]
        raws = await r.mget(keys)
        return [cluster_from_json(v) for v in raws if v]

    # -- edges ------------------------------------------------------------------- #
    async def put_edge(self, record: EdgeRecord) -> None:
        r = self._get_client()
        key = _ns(record.session_id, "edges")
        pipe = r.pipeline()
        pipe.rpush(key, to_json(record))
        pipe.sadd(_SESSIONS_KEY, record.session_id)
        await pipe.execute()
        await self._touch(r, key)

    async def get_edges(self, session_id: str) -> List[EdgeRecord]:
        r = self._get_client()
        raws = await r.lrange(_ns(session_id, "edges"), 0, -1)
        return [edge_from_json(v) for v in raws]

    # -- lifecycle ---------------------------------------------------------------- #
    async def delete_session(self, session_id: str) -> None:
        r = self._get_client()
        pattern = _ns(session_id, "*")
        keys = [k async for k in r.scan_iter(match=pattern)]
        if keys:
            await r.delete(*keys)
        await r.srem(_SESSIONS_KEY, session_id)

    async def list_sessions(self) -> List[str]:
        r = self._get_client()
        return sorted(await r.smembers(_SESSIONS_KEY))

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
