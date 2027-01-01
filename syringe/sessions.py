"""Saved sessions for the CLI and MCP server: which one to use, and how to add to
it and draw from it. Every call loads the session from disk and saves it back, so
all processes see the same memory."""
from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from .core.graph import Syringe
from .core.messages import (
    Message,
    coerce_message,
    extract_system_messages,
    split_into_exchanges,
)
from .providers import OFFLINE, build_setup
from .storage import SessionConflictError, SQLiteGraphStore

_SAVE_ATTEMPTS = 5
OFFLINE_NOTE = "offline (no LLM): only the most recent turns are returned"


@dataclass
class IngestResult:
    session_id: str
    turn_ids: List[int]
    topics: List[str]
    total_turns: int
    mode: str
    warnings: List[str] = field(default_factory=list)


@dataclass
class DrawResult:
    session_id: str
    session_found: bool
    context: str
    total_tokens: int
    turn_ids: List[int]
    mode: str
    warnings: List[str] = field(default_factory=list)


@dataclass
class SessionInfo:
    session_id: str
    turns: int
    updated_at: str


# -- which session ----------------------------------------------------------- #

def default_session_id(require_project: bool = False) -> str:
    """``$SYRINGE_SESSION``, else one session per project folder: the git root, or
    the current folder outside a git repository (an error if ``require_project``)."""
    named = os.getenv("SYRINGE_SESSION")
    if named:
        return named
    cwd = Path.cwd().resolve()
    root = next((p for p in (cwd, *cwd.parents) if (p / ".git").exists()), None)
    if root is None and require_project:
        raise ValueError("not in a git project, so there is no default session; pass a session_id")
    root = root or cwd
    # The path hash keeps two folders with the same name apart.
    return f"{root.name or 'root'}-{hashlib.sha256(str(root).encode()).hexdigest()[:6]}"


# -- messages ----------------------------------------------------------------- #

def _parse_message(raw: Any, position: int) -> Message:
    if not isinstance(raw, dict) or "role" not in raw:
        raise ValueError(f"message {position} must be an object with 'role' and 'content'")
    content = raw.get("content")
    if isinstance(content, list):
        if not all(isinstance(b, dict) and isinstance(b.get("text"), str) for b in content):
            raise ValueError(f"message {position} has non-text content; only text is supported")
        content = "\n".join(b["text"] for b in content)
    if content is not None and not isinstance(content, str):
        raise ValueError(f"message {position} content must be text")
    calls = raw.get("tool_calls")
    if calls is not None and not (isinstance(calls, list)
                                  and all(isinstance(c, dict) for c in calls)):
        raise ValueError(f"message {position} tool_calls must be a list of objects")
    try:
        return coerce_message({**raw, "content": content})
    except ValueError as error:
        raise ValueError(f"message {position}: {error}") from error


def parse_exchanges(messages: Any) -> Tuple[List[Message], List[List[Message]]]:
    """Check a message list; return its system messages and its exchanges."""
    if isinstance(messages, dict) and "messages" in messages:
        messages = messages["messages"]
    if not isinstance(messages, list):
        raise ValueError("expected a list of messages")
    parsed = [_parse_message(raw, i) for i, raw in enumerate(messages, 1)]
    exchanges = split_into_exchanges(parsed)
    if not exchanges:
        raise ValueError("there are no user or assistant messages to save")
    if exchanges[0][0].role != "user":
        raise ValueError("the first message must be from the user")
    if not all(exchange[0].content.strip() for exchange in exchanges):
        raise ValueError("user messages can't be empty")
    return extract_system_messages(parsed), exchanges


# -- sessions ------------------------------------------------------------------ #

@contextmanager
def _collect_warnings() -> Iterator[List[str]]:
    """Syringe carries on when an LLM or embedding call fails, and logs it. Collect
    those logs, or a bad API key would look like an empty memory. (A tracer would
    see them too, but would also record prompts in the observability database.)"""
    messages: List[str] = []
    thread = threading.get_ident()

    class Collector(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            if record.thread == thread and record.getMessage() not in messages:
                messages.append(record.getMessage())

    logger, handler = logging.getLogger("syringe.degrade"), Collector()
    logger.addHandler(handler)
    try:
        yield messages
    finally:
        logger.removeHandler(handler)


class SessionService:
    def __init__(self, store: Optional[SQLiteGraphStore] = None):
        self.store = store or SQLiteGraphStore()
        self._ingest_lock = threading.Lock()    # avoids conflicts within one process

    def _open(self, session_id: str) -> Tuple[str, bool, Dict[str, Any]]:
        saved = self.store.describe_sessions(session_id)
        provider, setup = build_setup(*((saved[0]["protocol"], saved[0]["embedding_model"])
                                        if saved else ()))
        return provider, bool(saved), setup

    def ingest(self, session_id: str, messages: Any) -> IngestResult:
        """Add complete exchanges to a session, creating it if needed."""
        if not session_id.strip():
            raise ValueError("the session name can't be empty")
        system, exchanges = parse_exchanges(messages)
        with self._ingest_lock, _collect_warnings() as warnings:
            for attempt in range(1, _SAVE_ATTEMPTS + 1):
                provider, exists, setup = self._open(session_id)
                sg = (Syringe.load(self.store, session_id, **setup) if exists
                      else Syringe(session_id=session_id, **setup))
                sg.system_messages.extend(m for m in system if m not in sg.system_messages)
                turns = [sg.inject_messages(exchange) for exchange in exchanges]
                try:
                    sg.save(self.store)
                    break
                except SessionConflictError:    # another process saved first
                    if attempt == _SAVE_ATTEMPTS:
                        raise
        return IngestResult(
            session_id=session_id, turn_ids=[t.turn_id for t in turns],
            topics=list(dict.fromkeys(sg.clusters[t.cluster_id].label for t in turns)),
            total_turns=len(sg.turns), mode=provider, warnings=warnings)

    def draw(self, session_id: str, query: str) -> DrawResult:
        """The saved context relevant to ``query``. Never changes the session."""
        if not query.strip():
            raise ValueError("the query can't be empty")
        provider, exists, setup = self._open(session_id)
        if not exists:
            return DrawResult(session_id, False, "", 0, [], provider)
        with _collect_warnings() as warnings:
            dose = Syringe.load(self.store, session_id, **setup).draw(query)
        if provider == OFFLINE:
            warnings.append(OFFLINE_NOTE)
        return DrawResult(
            session_id=session_id, session_found=True, context=dose.to_string(),
            total_tokens=dose.total_tokens, turn_ids=list(dose.referenced_turn_ids),
            mode=provider, warnings=warnings)

    def list_sessions(self) -> List[SessionInfo]:
        """Saved sessions, most recently updated first."""
        return [SessionInfo(s["session_id"], s["turns"], s["updated_at"])
                for s in self.store.describe_sessions()]

    def delete(self, session_id: str) -> None:
        if not self.store.describe_sessions(session_id):
            raise LookupError(f"no saved session {session_id!r}")
        asyncio.run(self.store.delete_session(session_id))
