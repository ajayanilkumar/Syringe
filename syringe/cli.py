"""The ``syringe`` command. Results go to stdout; everything else to stderr."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, List, Optional

from .sessions import SessionService, default_session_id


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="syringe", description="Session memory for AI agents.")
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")

    session = argparse.ArgumentParser(add_help=False)
    session.add_argument("-s", "--session", metavar="NAME",
                         help="session to use (default: $SYRINGE_SESSION, else this project's)")
    as_json = argparse.ArgumentParser(add_help=False)
    as_json.add_argument("--json", action="store_true", help="print the full result as JSON")

    ingest = commands.add_parser("ingest", parents=[session, as_json],
                                 help="save messages to a session")
    ingest.add_argument("file", nargs="?",
                        help="JSON list of {role, content} messages (default: piped input)")
    ingest.add_argument("-u", "--user", metavar="TEXT", help="what the user said")
    ingest.add_argument("-a", "--assistant", metavar="TEXT", help="what the assistant answered")

    draw = commands.add_parser("draw", parents=[session, as_json],
                               help="print the saved context relevant to a question")
    draw.add_argument("query")

    commands.add_parser("ls", parents=[as_json], help="list sessions")
    commands.add_parser("rm", help="delete a session").add_argument("session")
    commands.add_parser("mcp", help="start the MCP server (stdio)")
    return parser


def _read_messages(args: argparse.Namespace) -> Any:
    has_text = args.user is not None or args.assistant is not None
    if has_text and args.file:
        raise ValueError("use either a file or -u/-a, not both")
    if has_text:
        if args.user is None or args.assistant is None:
            raise ValueError("-u and -a go together")
        return [{"role": "user", "content": args.user},
                {"role": "assistant", "content": args.assistant}]
    if args.file and args.file != "-":
        text = Path(args.file).read_text(encoding="utf-8")
    elif args.file == "-" or not sys.stdin.isatty():
        text = sys.stdin.read()
    else:
        text = ""
    if not text.strip():
        raise ValueError("nothing to save: use -u and -a, a JSON file, or piped JSON")
    try:
        return json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"the input isn't valid JSON: {error}") from error


def _report(result: Any, as_json: bool, text: str) -> None:
    print(f"session: {result.session_id}", file=sys.stderr)
    for warning in result.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    if as_json:
        print(json.dumps(asdict(result), ensure_ascii=False))
    elif text:
        print(text)


def _run(args: argparse.Namespace) -> None:
    if args.command == "mcp":
        from .mcp_server import serve
        serve()
        return
    if args.command == "ingest":
        messages = _read_messages(args)
        result = SessionService().ingest(args.session or default_session_id(), messages)
        _report(result, args.json, f"Saved {len(result.turn_ids)} turn(s), "
                                   f"{result.total_turns} in total")
    elif args.command == "draw":
        result = SessionService().draw(args.session or default_session_id(), args.query)
        if not result.session_found:
            print("nothing saved in this session yet", file=sys.stderr)
        _report(result, args.json, result.context)
    elif args.command == "ls":
        sessions = SessionService().list_sessions()
        if args.json:
            print(json.dumps([asdict(s) for s in sessions], ensure_ascii=False))
        for s in [] if args.json else sessions:
            print(f"{s.session_id}\t{s.turns} turns\t{s.updated_at}")
    elif args.command == "rm":
        SessionService().delete(args.session)
        print(f"Deleted {args.session}", file=sys.stderr)


def main(argv: Optional[List[str]] = None) -> int:
    args = _parser().parse_args(argv)
    try:
        _run(args)
    except KeyboardInterrupt:
        return 130
    except Exception as error:  # noqa: BLE001 - a CLI reports errors, not tracebacks
        print(f"syringe: error: {error or type(error).__name__}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
