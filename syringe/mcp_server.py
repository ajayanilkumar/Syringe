"""MCP server: lets an agent save to and draw from Syringe sessions itself.

``build_server`` defines the tools and ``serve`` runs them over stdio, so another
transport can be added without touching the tools.
"""
from __future__ import annotations

import sys
from contextlib import contextmanager
from typing import Any, Iterator, List, Literal, Optional

from pydantic import BaseModel, Field

from .sessions import DrawResult, IngestResult, SessionInfo, SessionService, default_session_id

_INSTRUCTIONS = """Syringe is long-term memory for this project.
- Before answering anything that may depend on earlier work or decisions, call `draw` with the question.
- After answering, call `ingest` with only the new messages: the user's message and your answer. Ingesting the same messages twice stores them twice.
- Leave out session_id to use this project's memory. Pass one only if the user names a separate session, or if a tool says one is needed."""


class ChatMessage(BaseModel):
    role: Literal["user", "assistant", "tool", "system"]
    content: str
    name: Optional[str] = Field(default=None, description="Tool name, for tool messages")


def build_server(service: Optional[SessionService] = None) -> Any:
    from mcp.server import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
    from mcp.types import ToolAnnotations

    service = service or SessionService()
    server = MCPServer("syringe", instructions=_INSTRUCTIONS)
    read_only = ToolAnnotations(read_only_hint=True)

    @contextmanager
    def readable_errors() -> Iterator[None]:
        """Only a ToolError's message reaches the agent."""
        try:
            yield
        except Exception as error:
            raise ToolError(str(error) or type(error).__name__) from error

    @server.tool(annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False))
    def ingest(messages: List[ChatMessage], session_id: Optional[str] = None) -> IngestResult:
        """Save new messages to memory. Pass complete exchanges, starting with the
        user's message, and only messages that haven't been saved before."""
        with readable_errors():
            return service.ingest(session_id or default_session_id(require_project=True),
                                  [m.model_dump(exclude_none=True) for m in messages])

    @server.tool(annotations=read_only)
    def draw(query: str, session_id: Optional[str] = None) -> DrawResult:
        """Recall saved context relevant to a question. Call this before answering
        anything that may depend on earlier work. Check `warnings`: if a provider
        call failed, memory may exist but not be shown."""
        with readable_errors():
            return service.draw(session_id or default_session_id(require_project=True), query)

    @server.tool(annotations=read_only)
    def list_sessions() -> List[SessionInfo]:
        """List saved sessions, most recently updated first."""
        with readable_errors():
            return service.list_sessions()

    return server


def serve() -> None:
    if sys.version_info < (3, 11):
        raise RuntimeError("the MCP server needs Python 3.11 or newer")
    try:
        server = build_server()
    except ImportError as error:
        raise RuntimeError("the MCP server needs the 'mcp' package: "
                           "pip install 'mcp>=2,<3'") from error
    server.run()
