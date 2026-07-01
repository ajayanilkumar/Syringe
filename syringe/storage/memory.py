"""In-memory reference implementations of GraphStore / VectorIndex / BlobStore.

These exist for three reasons:
  1. A working default so ``syringe/storage`` is usable with zero external
     infra (mirrors ``ExtractiveLLM``/``HashingEmbeddingModel`` as the
     zero-dependency default for the existing LLM/embedding interfaces).
  2. The reference behavior every real backend's contract test is checked
     against (see syringe/tests/storage/test_contract.py).
  3. A fast, deterministic target for unit tests that don't want real I/O.

Not a rewrite of SessionGraph's dict-based storage — this is the SAME shape
(dicts keyed by id) but behind the new async interfaces, additionally
partitioned by session_id (SessionGraph today is one object per session, so it
never needed that key; a shared store does).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from .interfaces import BlobStore, GraphStore, VectorIndex
from .records import ArtifactRecord, ClusterRecord, EdgeRecord, TurnRecord, VectorHit


def _cosine(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class InMemoryGraphStore(GraphStore):
    def __init__(self) -> None:
        self._turns: Dict[Tuple[str, int], TurnRecord] = {}
        self._artifacts: Dict[Tuple[str, str], ArtifactRecord] = {}
        self._clusters: Dict[Tuple[str, str], ClusterRecord] = {}
        self._edges: Dict[str, List[EdgeRecord]] = {}

    async def put_turn(self, record: TurnRecord) -> None:
        self._turns[(record.session_id, record.turn_id)] = record

    async def get_turn(self, session_id: str, turn_id: int) -> Optional[TurnRecord]:
        return self._turns.get((session_id, turn_id))

    async def get_turns(self, session_id: str) -> List[TurnRecord]:
        return [t for (sid, _), t in self._turns.items() if sid == session_id]

    async def put_artifact(self, record: ArtifactRecord) -> None:
        self._artifacts[(record.session_id, record.artifact_id)] = record

    async def get_artifact(self, session_id: str, artifact_id: str) -> Optional[ArtifactRecord]:
        return self._artifacts.get((session_id, artifact_id))

    async def get_artifacts(self, session_id: str) -> List[ArtifactRecord]:
        return [a for (sid, _), a in self._artifacts.items() if sid == session_id]

    async def put_cluster(self, record: ClusterRecord) -> None:
        self._clusters[(record.session_id, record.cluster_id)] = record

    async def get_cluster(self, session_id: str, cluster_id: str) -> Optional[ClusterRecord]:
        return self._clusters.get((session_id, cluster_id))

    async def get_clusters(self, session_id: str) -> List[ClusterRecord]:
        return [c for (sid, _), c in self._clusters.items() if sid == session_id]

    async def put_edge(self, record: EdgeRecord) -> None:
        self._edges.setdefault(record.session_id, []).append(record)

    async def get_edges(self, session_id: str) -> List[EdgeRecord]:
        return list(self._edges.get(session_id, []))

    async def delete_session(self, session_id: str) -> None:
        for store in (self._turns, self._artifacts, self._clusters):
            for key in [k for k in store if k[0] == session_id]:
                del store[key]
        self._edges.pop(session_id, None)

    async def list_sessions(self) -> List[str]:
        sids = {sid for sid, _ in self._turns} | {sid for sid, _ in self._artifacts}
        sids |= {sid for sid, _ in self._clusters} | set(self._edges)
        return sorted(sids)


class InMemoryVectorIndex(VectorIndex):
    """Brute-force cosine kNN — behaviorally identical to Syringe's current
    in-process retrieval, just behind the VectorIndex interface."""

    def __init__(self) -> None:
        self._vecs: Dict[str, Dict[Tuple[str, str], List[float]]] = {}

    async def upsert(self, session_id: str, ref_id: str, kind: str,
                     embedding: List[float]) -> None:
        self._vecs.setdefault(session_id, {})[(kind, ref_id)] = list(embedding)

    async def query(self, session_id: str, embedding: List[float], top_k: int,
                    kind: Optional[str] = None) -> List[VectorHit]:
        space = self._vecs.get(session_id, {})
        scored = [
            VectorHit(ref_id=rid, score=_cosine(embedding, vec), kind=k)
            for (k, rid), vec in space.items()
            if kind is None or k == kind
        ]
        scored.sort(key=lambda h: h.score, reverse=True)
        return scored[:top_k]

    async def delete(self, session_id: str, ref_id: str, kind: str) -> None:
        self._vecs.get(session_id, {}).pop((kind, ref_id), None)

    async def delete_session(self, session_id: str) -> None:
        self._vecs.pop(session_id, None)


class InMemoryBlobStore(BlobStore):
    def __init__(self) -> None:
        self._blobs: Dict[str, bytes] = {}
        self._by_session: Dict[str, List[str]] = {}
        self._counter = 0

    async def put(self, session_id: str, key: str, data: bytes,
                  content_type: str = "application/octet-stream") -> str:
        self._counter += 1
        blob_ref = f"mem://{session_id}/{key}#{self._counter}"
        self._blobs[blob_ref] = data
        self._by_session.setdefault(session_id, []).append(blob_ref)
        return blob_ref

    async def get(self, blob_ref: str) -> Optional[bytes]:
        return self._blobs.get(blob_ref)

    async def delete(self, blob_ref: str) -> None:
        self._blobs.pop(blob_ref, None)

    async def delete_session(self, session_id: str) -> None:
        for ref in self._by_session.pop(session_id, []):
            self._blobs.pop(ref, None)
