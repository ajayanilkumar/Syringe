"""The session service, and the CLI and MCP server built on it. All offline."""
from __future__ import annotations

import asyncio
import io
import json
import os
import subprocess
import sys

import pytest

from syringe import DataAnalyticsProtocol, Syringe
from syringe.cli import main
from syringe.embeddings import HashingEmbeddingModel
from syringe.providers import ProviderError, build_setup
from syringe.sessions import SessionService, default_session_id, parse_exchanges
from syringe.storage import SessionConflictError, SQLiteGraphStore

EXCHANGE = [{"role": "user", "content": "Which database?"},
            {"role": "assistant", "content": "SQLite"}]


@pytest.fixture(autouse=True)
def project(tmp_path, monkeypatch):
    """A git project to work in, a private database, and no provider settings."""
    for name in list(os.environ):
        if name.startswith("SYRINGE_") or name.endswith("_API_KEY"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("SYRINGE_SESSIONS_DB", str(tmp_path / "sessions.db"))
    folder = tmp_path / "project"
    (folder / ".git").mkdir(parents=True)
    (folder / "src").mkdir()
    monkeypatch.chdir(folder)
    return folder


def pipe(monkeypatch, text, tty=False):
    stdin = io.StringIO(text)
    stdin.isatty = lambda: tty
    monkeypatch.setattr(sys, "stdin", stdin)


# -- which session --------------------------------------------------------- #

def test_default_session_is_shared_across_the_project(project, monkeypatch):
    at_root = default_session_id()
    monkeypatch.chdir(project / "src")
    assert default_session_id() == at_root
    assert at_root.startswith("project-")


def test_folders_with_the_same_name_do_not_share(project, tmp_path, monkeypatch):
    first = default_session_id()
    other = tmp_path / "elsewhere" / "project"
    (other / ".git").mkdir(parents=True)
    monkeypatch.chdir(other)
    assert default_session_id() != first


def test_environment_overrides_the_project(monkeypatch):
    monkeypatch.setenv("SYRINGE_SESSION", "mine")
    assert default_session_id() == "mine"


def test_outside_a_project(tmp_path, monkeypatch):
    plain = tmp_path / "plain"
    plain.mkdir()
    monkeypatch.chdir(plain)
    assert default_session_id().startswith("plain-")
    with pytest.raises(ValueError, match="session_id"):
        default_session_id(require_project=True)


# -- messages ---------------------------------------------------------------- #

@pytest.mark.parametrize("messages, error", [
    ("hello", "list of messages"),
    ([], "no user or assistant"),
    (["hi"], "message 1"),
    ([{"role": "robot", "content": "x"}], "unknown role"),
    ([{"role": "assistant", "content": "x"}], "first message"),
    ([{"role": "user", "content": " "}], "empty"),
    ([{"role": "user", "content": 5}], "must be text"),
    ([{"role": "user", "content": [{"type": "image"}]}], "non-text"),
    ([{"role": "user", "content": "x", "tool_calls": "no"}], "tool_calls"),
])
def test_bad_messages_are_explained(messages, error):
    with pytest.raises(ValueError, match=error):
        parse_exchanges(messages)


def test_text_blocks_and_wrapped_lists_are_accepted():
    _, exchanges = parse_exchanges({"messages": [
        {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]})
    assert exchanges[0][0].content == "a\nb"


# -- providers ---------------------------------------------------------------- #

def test_offline_without_keys():
    mode, setup = build_setup()
    assert mode == "offline" and isinstance(setup["embedding_model"], HashingEmbeddingModel)


def test_a_key_selects_its_provider(monkeypatch):
    pytest.importorskip("openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    mode, setup = build_setup()
    assert mode == "openai" and type(setup["embedding_model"]).__name__ == "OpenAIEmbeddingModel"


def test_offline_can_be_forced(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("SYRINGE_LLM_PROVIDER", "offline")
    monkeypatch.setenv("SYRINGE_EMBEDDING_PROVIDER", "offline")
    assert build_setup()[0] == "offline"


@pytest.mark.parametrize("name, value, error", [
    ("SYRINGE_LLM_PROVIDER", "openai", "OPENAI_API_KEY"),
    ("SYRINGE_EMBEDDING_PROVIDER", "gemini", "GEMINI_API_KEY"),
    ("SYRINGE_EMBEDDING_PROVIDER", "nope", "unknown embedding"),
    ("SYRINGE_LLM_PROVIDER", "nope", "unknown LLM"),
])
def test_bad_provider_settings_are_explained(monkeypatch, name, value, error):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=error):
        build_setup()


def test_missing_package_is_explained(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setitem(sys.modules, "openai", None)
    with pytest.raises(ProviderError, match="pip install openai"):
        build_setup()


# -- service ------------------------------------------------------------------- #

def test_ingest_then_draw():
    saved = SessionService().ingest("s", [{"role": "system", "content": "Be brief."},
                                          *EXCHANGE, *EXCHANGE])
    assert saved.turn_ids == [0, 1] and saved.total_turns == 2 and saved.topics
    drawn = SessionService().draw("s", "which database")
    assert "SQLite" in drawn.context and drawn.session_found and drawn.turn_ids
    assert any("offline" in w for w in drawn.warnings)


def test_unknown_session_draws_nothing_and_is_not_created():
    service = SessionService()
    result = service.draw("nope", "anything")
    assert not result.session_found and result.context == ""
    assert service.list_sessions() == []


def test_session_keeps_the_setup_it_was_created_with(monkeypatch):
    store = SQLiteGraphStore()
    sg = Syringe(session_id="py", protocol=DataAnalyticsProtocol(),
                 embedding_model=HashingEmbeddingModel())
    sg.inject_messages(EXCHANGE)
    sg.save(store)
    monkeypatch.setenv("SYRINGE_EMBEDDING_PROVIDER", "openai")
    assert SessionService(store).ingest("py", EXCHANGE).total_turns == 2


def test_conflict_is_retried_then_reported(monkeypatch):
    service = SessionService()
    service.ingest("s", EXCHANGE)
    real_save, calls = Syringe.save, []

    def save(sg, store):
        calls.append(1)
        if len(calls) == 1:     # someone else saves first
            monkeypatch.setattr(Syringe, "save", real_save)
            SessionService().ingest("s", EXCHANGE)
            monkeypatch.setattr(Syringe, "save", save)
        real_save(sg, store)

    monkeypatch.setattr(Syringe, "save", save)
    assert service.ingest("s", EXCHANGE).total_turns == 3

    def always_conflict(sg, store):
        raise SessionConflictError("busy")
    monkeypatch.setattr(Syringe, "save", always_conflict)
    with pytest.raises(SessionConflictError):
        service.ingest("s", EXCHANGE)


def test_failed_retrieval_is_reported(monkeypatch):
    service = SessionService()
    service.ingest("s", EXCHANGE)

    def broken(self, text):
        raise RuntimeError("bad key")
    monkeypatch.setattr(HashingEmbeddingModel, "embed", broken)
    assert any("bad key" in w for w in service.draw("s", "database").warnings)


# -- CLI ------------------------------------------------------------------------ #

def test_cli_round_trip(project, monkeypatch, capsys):
    assert main(["ingest", "-u", "Which database?", "-a", "SQLite"]) == 0
    assert "session: project-" in capsys.readouterr().err
    monkeypatch.chdir(project / "src")
    assert main(["draw", "database"]) == 0
    out = capsys.readouterr()
    assert "SQLite" in out.out and "session:" not in out.out
    assert main(["ls"]) == 0
    name = capsys.readouterr().out.split("\t")[0]
    assert main(["rm", name]) == 0
    capsys.readouterr()
    assert main(["ls", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == []


@pytest.mark.parametrize("how", ["file", "pipe", "dash"])
def test_cli_reads_json(project, monkeypatch, capsys, how):
    text = json.dumps(EXCHANGE)
    (project / "m.json").write_text(text)
    pipe(monkeypatch, text)
    args = {"file": ["m.json"], "pipe": [], "dash": ["-"]}[how]
    assert main(["ingest", "-s", "x", "--json", *args]) == 0
    assert json.loads(capsys.readouterr().out)["turn_ids"] == [0]


@pytest.mark.parametrize("args, stdin, error", [
    (["ingest"], "", "nothing to save"),
    (["ingest"], "{oops", "valid JSON"),
    (["ingest", "-u", "x"], "", "go together"),
    (["ingest", "m.json", "-u", "x", "-a", "y"], "", "not both"),
    (["ingest", "missing.json"], "", "missing.json"),
    (["ingest", "-s", " ", "-u", "x", "-a", "y"], "", "session name"),
    (["draw", " "], "", "query"),
    (["rm", "nope"], "", "nope"),
])
def test_cli_errors(monkeypatch, capsys, args, stdin, error):
    pipe(monkeypatch, stdin)
    assert main(args) == 1
    out = capsys.readouterr()
    assert error in out.err and out.out == ""


def test_cli_asks_for_input_instead_of_waiting(monkeypatch, capsys):
    pipe(monkeypatch, "", tty=True)
    assert main(["ingest"]) == 1


def test_processes_ingesting_at_once_lose_no_turns():
    code = ("from syringe.sessions import SessionService\n"
            "for i in range(5): SessionService().ingest('s', "
            "[{'role': 'user', 'content': f'q{i}'}, {'role': 'assistant', 'content': 'a'}])")
    running = [subprocess.Popen([sys.executable, "-c", code],
                                env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
               for _ in range(2)]
    assert [p.wait() for p in running] == [0, 0]
    assert SessionService().list_sessions()[0].turns == 10


# -- MCP ------------------------------------------------------------------------- #

def _mcp(run, **kwargs):
    """Run ``run(client)`` against an in-process server."""
    mcp = pytest.importorskip("mcp")
    from syringe.mcp_server import build_server

    async def session():
        async with mcp.Client(build_server(**kwargs)) as client:
            return await run(client)
    return asyncio.run(session())


def test_mcp_shares_memory_with_the_cli(capsys):
    main(["ingest", "-u", "Which cache?", "-a", "Redis"])

    async def run(client):
        tools = {t.name: t for t in (await client.list_tools()).tools}
        assert set(tools) == {"ingest", "draw", "list_sessions"}
        assert tools["draw"].annotations.read_only_hint
        assert "draw" in client.instructions
        saved = await client.call_tool("ingest", {"messages": EXCHANGE})
        assert not saved.is_error and saved.structured_content["total_turns"] == 2
        drawn = (await client.call_tool("draw", {"query": "cache and database"})).structured_content
        assert "Redis" in drawn["context"] and "SQLite" in drawn["context"]
        listed = (await client.call_tool("list_sessions", {})).structured_content["result"]
        assert listed[0]["turns"] == 2
    _mcp(run)


def test_mcp_explains_errors(tmp_path, monkeypatch):
    plain = tmp_path / "plain"
    plain.mkdir()
    monkeypatch.chdir(plain)

    async def run(client):
        result = await client.call_tool("draw", {"query": "x"})
        assert result.is_error and "session_id" in result.content[0].text
        named = await client.call_tool("draw", {"query": "x", "session_id": "s"})
        assert not named.is_error
    _mcp(run)


def test_mcp_missing_package_is_explained(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "mcp", None)
    monkeypatch.setitem(sys.modules, "mcp.server", None)
    assert main(["mcp"]) == 1
    err = capsys.readouterr().err
    assert "pip install" in err or "Python 3.11" in err
