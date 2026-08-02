"""Message-list schema for Syringe exchanges (SCHEMA_REDESIGN.md).

The industry-standard message shape (OpenAI/Anthropic/Gemini) is the lingua franca
every agent framework speaks. Syringe ingests a list of these and treats one
EXCHANGE (user message up to but excluding the next user message) as one TurnNode.

Closed role vocabulary — users compose ANY permutation but cannot invent roles:
    system | user | assistant | tool

Key rule — ArtifactNode activation is SCHEMA-driven, not DOMAIN-driven:
an exchange yields artifacts iff it contains `tool` messages. The protocol then
TYPES/fragments each artifact (DataFrame vs SQL vs blob). Activation never knows the
domain; typing does. So LoCoMo (no tool msgs) is naturally two-tier; CoSQL (tool
msgs) is three-tier — decided by the messages, not by any "if this is SQL" check.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

ROLES = ("system", "user", "assistant", "tool")


@dataclass
class Message:
    """One message in the standard agent shape. ``tool_calls`` appears on assistant
    messages; ``tool_call_id`` links a tool message to the call it answers."""
    role: str
    content: str = ""
    tool_calls: Optional[List[Dict[str, Any]]] = None      # [{name, arguments, ...}]
    tool_call_id: Optional[str] = None
    name: Optional[str] = None                              # tool name (on tool msgs)
    metadata: Dict[str, Any] = field(default_factory=dict)  # e.g. raw tool output object

    def __post_init__(self):
        if self.role not in ROLES:
            raise ValueError(
                f"unknown role {self.role!r}; allowed: {ROLES}. New roles are not "
                f"permitted (closed vocabulary) — compose the existing roles instead."
            )


def coerce_message(m: Any) -> Message:
    """Accept a Message or a plain dict (OpenAI shape) and return a Message."""
    if isinstance(m, Message):
        return m
    if isinstance(m, dict):
        return Message(
            role=m.get("role", "user"),
            content=m.get("content") or "",
            tool_calls=m.get("tool_calls"),
            tool_call_id=m.get("tool_call_id"),
            name=m.get("name"),
            metadata={k: v for k, v in m.items()
                      if k not in ("role", "content", "tool_calls", "tool_call_id", "name")},
        )
    raise TypeError(f"cannot coerce {type(m)} to Message")


# --------------------------------------------------------------------------- #
# Exchange segmentation
# --------------------------------------------------------------------------- #

def split_into_exchanges(messages: List[Message]) -> List[List[Message]]:
    """Segment a flat message stream into EXCHANGES.

    An exchange runs from one ``user`` message up to (but excluding) the next
    ``user`` message, so it can contain chained ``assistant``/``tool`` steps
    (multi-step tool use before the user sees the final answer). ``system`` messages
    are NOT exchange content — callers handle them separately (stored as session
    metadata). Leading non-user messages (before any user msg) form their own
    exchange so nothing is dropped.
    """
    exchanges: List[List[Message]] = []
    cur: List[Message] = []
    for m in messages:
        if m.role == "system":
            continue  # system handled by the caller as session metadata
        if m.role == "user" and cur:
            exchanges.append(cur)
            cur = [m]
        else:
            cur.append(m)
    if cur:
        exchanges.append(cur)
    return exchanges


def extract_system_messages(messages: List[Message]) -> List[Message]:
    """Pull out ``system`` messages (stored once as session metadata, kept out of
    per-exchange memory so they don't pollute retrieval)."""
    return [m for m in messages if m.role == "system"]


# --------------------------------------------------------------------------- #
# Derived views over an exchange (what the cascade matches / stores)
# --------------------------------------------------------------------------- #

def exchange_user_text(exchange: List[Message]) -> str:
    """The intent anchor the gate/router/cluster match on. Priority:
    1. first user message content (normal chat/tool exchange),
    2. else the assistant's action — its content, or a rendering of its tool calls
       (for user-less exchanges like AppWorld REPL steps, where the *code/action* is
       the intent, NOT the tool output),
    3. else any non-empty content (last resort).
    Tool OUTPUTS are never the anchor (they're effects, not intent)."""
    for m in exchange:
        if m.role == "user" and m.content.strip():
            return m.content
    for m in exchange:
        if m.role == "assistant":
            if m.content.strip():
                return m.content
            if m.tool_calls:
                return "; ".join(_describe_call(tc) for tc in m.tool_calls)
    for m in exchange:
        if m.role != "tool" and m.content.strip():
            return m.content
    # only tool messages left -> use their content rather than nothing
    for m in exchange:
        if m.content.strip():
            return m.content
    return ""


def _describe_call(tc: Any) -> str:
    """Render a tool call as an intent string (name + key args)."""
    name = _call_name(tc)
    args = tc.get("arguments") if isinstance(tc, dict) else None
    if args is None and isinstance(tc, dict):
        args = (tc.get("function") or {}).get("arguments")
    if isinstance(args, dict):
        # prefer a 'code'/'sql'/'query' arg as the human-readable intent
        for key in ("code", "sql", "query", "input"):
            if key in args and str(args[key]).strip():
                return f"{name}: {str(args[key])[:160]}"
        return f"{name}({', '.join(f'{k}={str(v)[:40]}' for k, v in list(args.items())[:3])})"
    if isinstance(args, str) and args.strip():
        return f"{name}: {args[:160]}"
    return name


def exchange_final_response(exchange: List[Message]) -> str:
    """The last assistant message's content — the final answer the user saw."""
    for m in reversed(exchange):
        if m.role == "assistant" and m.content.strip():
            return m.content
    return ""


def exchange_tool_messages(exchange: List[Message]) -> List[Message]:
    """The ``tool`` messages — these (and only these) ACTIVATE the artifact tier."""
    return [m for m in exchange if m.role == "tool"]


def exchange_tool_calls(exchange: List[Message]) -> List[Dict[str, Any]]:
    """Flattened tool calls across the exchange's assistant messages."""
    calls: List[Dict[str, Any]] = []
    for m in exchange:
        if m.role == "assistant" and m.tool_calls:
            calls.extend(m.tool_calls)
    return calls


# --------------------------------------------------------------------------- #
# The single rendering function (replaces the duplicated tool-agent templates)
# --------------------------------------------------------------------------- #

def render_exchange(exchange: List[Message], *, max_chars: int = 400,
                    include_tool_output: bool = False) -> str:
    """Render an exchange from WHATEVER roles are present. Empty parts don't render,
    so a chat exchange shows User/Assistant and a tool exchange additionally shows
    the tool steps — no hardcoded empty 'Tools used:' lines (the bug that made the
    summarizer reply 'please provide the content'). Used by every prompt site."""
    parts: List[str] = []
    for m in exchange:
        c = (m.content or "").strip()
        if m.role == "user" and c:
            parts.append(f"User: {c}")
        elif m.role == "assistant":
            if m.tool_calls:
                names = ", ".join(_call_name(tc) for tc in m.tool_calls)
                parts.append(f"Assistant called: {names}")
            if c:
                parts.append(f"Assistant: {c}")
        elif m.role == "tool":
            label = m.name or "tool"
            if include_tool_output and c:
                parts.append(f"[{label} output] {c}")
            else:
                parts.append(f"[{label} produced output]")
    text = " | ".join(parts)
    return text[:max_chars]


def _call_name(tc: Any) -> str:
    if isinstance(tc, dict):
        return tc.get("name") or (tc.get("function") or {}).get("name") or "tool"
    return getattr(tc, "name", "tool")


def render_turn(turn: Any, *, max_chars: int = 300, with_id: bool = True,
                prefer_summary: bool = True, with_date: bool = True,
                with_entities: bool = False) -> str:
    """Render a TurnNode for a cascade prompt — THE single rendering path.

    Uses the turn's ``.messages`` exchange when present (message path); otherwise
    falls back to the derived fields (legacy path). This replaces the duplicated
    "Turn N: ... | tools: ... | response: ..." templates that lived in the recency
    gate, turn selector, and completeness check — the duplication that caused the
    same tool-agent-framing bug to reappear in three files.

    ``prefer_summary``: lead with the LLM turn_summary if available (it's the
    distilled fact), then the rendered exchange/utterance as backup detail.

    ``with_date``: prefix the turn's ``event_date``. ON by default, because this
    is the path the TURN SELECTOR reads, and without it "when did X happen?" is
    judged from summaries that carry no time at all. Measured: asked when
    Caroline went to the support group, the selector chose a turn saying the
    group "made me feel accepted" over the one saying she "went yesterday" --
    from undated summaries the two look equally on-topic, and the dose then had
    no way to yield the right date.

    ``with_entities``: append the turn's own extracted entities/keyphrases as a
    trailing ``[entities: ...]`` tag, OUTSIDE the ``max_chars`` truncation (a
    long body must not crowd out the short entity list the selector needs to
    discriminate "mentions this org in passing" from "the entity this query is
    actually about"). Off by default (most render_turn call sites are the
    router's recent-turns view or the narrator, which already gets the full
    text) — turned on for the turn selector's candidate rendering.
    """
    tid = getattr(turn, "turn_id", "?")
    prefix = f"Turn {tid}: " if with_id else ""
    if with_date:
        d = (getattr(turn, "event_date", None) or "").strip()
        if d:
            prefix = f"[{d}] " + prefix
    summary = (getattr(turn, "turn_summary", "") or "").strip()
    msgs = getattr(turn, "messages", None)
    if msgs:
        body = render_exchange(msgs, max_chars=max_chars)
    else:
        # legacy turn: synthesize an exchange view from derived fields
        parts = []
        uq = (getattr(turn, "user_query", "") or "").strip()
        if uq:
            parts.append(f"User: {uq}")
        tcs = getattr(turn, "tool_calls", None) or []
        if tcs:
            names = ", ".join(getattr(tc, "tool_name", "tool") for tc in tcs)
            parts.append(f"Assistant called: {names}")
        resp = (getattr(turn, "agent_response", "") or "").strip()
        if resp:
            parts.append(f"Assistant: {resp[:200]}")
        body = " | ".join(parts)
    if prefer_summary and summary:
        text = f"{summary} || {body}" if body else summary
    else:
        text = body or summary
    rendered = (prefix + text)[:len(prefix) + max_chars]
    if with_entities:
        ents = list(getattr(turn, "entities", None) or [])
        kps = list(getattr(turn, "keyphrases", None) or [])
        tags = ents + [k for k in kps if k not in ents]
        if tags:
            rendered += f"  [entities: {', '.join(tags)}]"
    return rendered
