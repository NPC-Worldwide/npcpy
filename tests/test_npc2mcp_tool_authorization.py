"""Sanitized jinx names must match GeneratedTeam authorization and roster entries."""

import asyncio
import runpy
import sys
import types

import yaml

from npcpy.npc2mcp import build_project


class _RecordingServer:
    """Stand-in for FastMCP that records what the generated module registers."""

    def __init__(self, name):
        self.name = name
        self.tools, self.prompts, self.resources = {}, {}, {}

    def _register(self, registry, key):
        def decorator(fn):
            registry[key or fn.__name__] = fn
            return fn

        return decorator

    def tool(self, name=None):
        return self._register(self.tools, name)

    def prompt(self, name=None):
        return self._register(self.prompts, name)

    def resource(self, uri):
        return self._register(self.resources, uri)


def _write_team(tmp_path):
    team_dir = tmp_path / "npc_team"
    (team_dir / "jinxes").mkdir(parents=True)
    (team_dir / "t.ctx").write_text("model: gpt-4\nprovider: openai\n", encoding="utf-8")
    (team_dir / "researcher.npc").write_text(
        yaml.safe_dump(
            {
                "name": "researcher",
                "primary_directive": "You research topics.",
                "model": "gpt-4",
                "provider": "openai",
                "jinxes": ["web-search"],
            }
        ),
        encoding="utf-8",
    )
    (team_dir / "writer.npc").write_text(
        yaml.safe_dump(
            {
                "name": "writer",
                "primary_directive": "You write summaries.",
                "model": "gpt-4",
                "provider": "openai",
                "jinxes": ["echo"],
            }
        ),
        encoding="utf-8",
    )
    (team_dir / "jinxes" / "web-search.jinx").write_text(
        yaml.safe_dump(
            {
                "jinx_name": "web-search",
                "description": "Search the web",
                "inputs": ["query"],
                "steps": [
                    {
                        "name": "run",
                        "engine": "python",
                        "code": "output = 'searched:' + context['query']\n",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (team_dir / "jinxes" / "echo.jinx").write_text(
        yaml.safe_dump(
            {
                "jinx_name": "echo",
                "description": "Echo input",
                "inputs": ["text"],
                "steps": [
                    {
                        "name": "run",
                        "engine": "python",
                        "code": "output = 'echo:' + context['text']\n",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return team_dir


def test_hyphenated_jinx_passes_authorization_and_roster(tmp_path, monkeypatch):
    out = tmp_path / "out"
    build_project(str(_write_team(tmp_path)), str(out))

    fastmcp = types.ModuleType("mcp.server.fastmcp")
    fastmcp.FastMCP = _RecordingServer
    for name, module in {
        "mcp": types.ModuleType("mcp"),
        "mcp.server": types.ModuleType("mcp.server"),
        "mcp.server.fastmcp": fastmcp,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)

    server = runpy.run_path(str(out / "server.py"), run_name="generated_server")["mcp"]

    # Authorized NPC can invoke the sanitized MCP tool
    switch_res = asyncio.run(server.tools["_switch_npc"]("researcher"))
    assert "web_search" in switch_res
    assert "web-search" not in switch_res
    assert asyncio.run(server.tools["web_search"]("hello")) == "searched:hello"

    # Unauthorized NPC is rejected and told which NPC can run it
    asyncio.run(server.tools["_switch_npc"]("writer"))
    rejection = asyncio.run(server.tools["web_search"]("hello"))
    assert "not available to NPC 'writer'" in rejection
    assert "Available to: researcher." in rejection
    assert asyncio.run(server.tools["echo"]("hi")) == "echo:hi"

    # Roster and switch prompt advertise the registered MCP tool name
    roster = asyncio.run(server.resources["npc://team_roster"]())
    assert "web_search" in roster
    assert "web-search" not in roster
    prompt_out = asyncio.run(server.prompts["use_researcher"]())
    assert "web_search" in prompt_out
    assert "web-search" not in prompt_out
