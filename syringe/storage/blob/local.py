"""Local-filesystem BlobStore — for single-node deployments/dev, or as the
"cold tier" companion to a Postgres/Redis GraphStore when raw artifact
payloads (DataFrames, big JSON, images) shouldn't live in the relational store
or cache. No external dependency (stdlib only)."""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Optional
from uuid import uuid4

from ..interfaces import BlobStore


class LocalBlobStore(BlobStore):
    """Stores each blob as ``{root}/{session_id}/{key}-{uuid}.bin`` plus a
    sibling ``.meta`` file recording ``content_type``. File I/O runs in a
    thread via ``asyncio.to_thread`` so this doesn't block the event loop.
    """

    def __init__(self, root: str):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _session_dir(self, session_id: str) -> Path:
        d = self.root / session_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    async def put(self, session_id: str, key: str, data: bytes,
                  content_type: str = "application/octet-stream") -> str:
        safe_key = key.replace("/", "_")
        fname = f"{safe_key}-{uuid4().hex[:8]}.bin"
        path = self._session_dir(session_id) / fname

        def _write():
            path.write_bytes(data)
            path.with_suffix(".meta").write_text(content_type)

        await asyncio.to_thread(_write)
        return f"file://{path}"

    async def get(self, blob_ref: str) -> Optional[bytes]:
        path = Path(blob_ref[len("file://"):]) if blob_ref.startswith("file://") else Path(blob_ref)
        if not path.exists():
            return None
        return await asyncio.to_thread(path.read_bytes)

    async def delete(self, blob_ref: str) -> None:
        path = Path(blob_ref[len("file://"):]) if blob_ref.startswith("file://") else Path(blob_ref)

        def _rm():
            path.unlink(missing_ok=True)
            path.with_suffix(".meta").unlink(missing_ok=True)

        await asyncio.to_thread(_rm)

    async def delete_session(self, session_id: str) -> None:
        d = self.root / session_id

        def _rmtree():
            if not d.exists():
                return
            for p in d.iterdir():
                p.unlink(missing_ok=True)
            d.rmdir()

        await asyncio.to_thread(_rmtree)
