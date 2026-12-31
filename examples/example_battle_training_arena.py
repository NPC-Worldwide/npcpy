"""Battle.training MCP Arena Commander example for npcpy.

Demonstrates wiring the public battle.training Streamable HTTP MCP server
(`https://api.battle.training/mcp`) into an `npcpy` `NPC` agent as callable
Python tools so an agent can scout live ladders, read arena rules, and propose
tactical improvements to a JavaScript tank/submarine controller.

Usage:
    # Offline deterministic dry-run (no network or LLM key required)
    python examples/example_battle_training_arena.py --offline

    # Live read-only MCP discovery against https://api.battle.training/mcp
    python examples/example_battle_training_arena.py --live

    # Run with an npcpy NPC agent (requires a configured model/provider, e.g. ollama)
    python examples/example_battle_training_arena.py --live --run-npc --model muse-glimmer --provider ollama
"""
from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

DEFAULT_MCP_URL = "https://api.battle.training/mcp"
DEFAULT_PROTOCOL_VERSION = "2025-06-18"
USER_AGENT = "npcpy-battle-training-example/1.0"
LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Block HTTP redirects to avoid unintended host traversal."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            f"Redirects are disabled (attempted redirect to {newurl})",
            headers,
            fp,
        )


def validate_mcp_url(url: str) -> str:
    """Allow HTTPS endpoints and HTTP only on localhost/127.0.0.1 for tests."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("https", "http"):
        raise ValueError(f"Unsupported URL scheme: {parsed.scheme!r}")
    if not parsed.hostname:
        raise ValueError("MCP URL must include a hostname")
    if parsed.scheme == "http" and parsed.hostname not in LOCAL_HOSTS:
        raise ValueError("Plain HTTP is only permitted for localhost/127.0.0.1")
    return url


def parse_mcp_body(raw_body: str, content_type: str = "") -> dict[str, Any]:
    """Parse a Streamable HTTP MCP response (JSON or SSE data frames)."""
    text = raw_body.strip()
    if not text:
        return {}
    is_sse = (
        "text/event-stream" in content_type.lower() or text.startswith(("event:", "data:"))
    )
    if is_sse:
        frames: list[str] = []
        for line in text.splitlines():
            if line.startswith("data:"):
                payload = line[5:].strip()
                if payload and payload != "[DONE]":
                    frames.append(payload)
        if not frames:
            return {}
        parsed = json.loads(frames[-1])
        if not isinstance(parsed, dict):
            raise TypeError("Expected JSON object in SSE MCP frame")
        return parsed
    parsed = json.loads(text)
    if parsed is None:
        return {}
    if not isinstance(parsed, dict):
        raise TypeError("Expected JSON object in MCP response")
    return parsed


class BattleTrainingClient:
    """Stdlib-only Streamable HTTP MCP client for battle.training."""

    def __init__(self, url: str = DEFAULT_MCP_URL, timeout: float = 15.0) -> None:
        self.url = validate_mcp_url(url)
        self.timeout = timeout
        self.session_id: str | None = None
        self.protocol_version: str = DEFAULT_PROTOCOL_VERSION
        self._next_id = 1
        self._opener = urllib.request.build_opener(_NoRedirectHandler())

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "User-Agent": USER_AGENT,
        }
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        if payload.get("method") != "initialize":
            headers["MCP-Protocol-Version"] = self.protocol_version
        req = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode(),
            headers=headers,
            method="POST",
        )
        with self._opener.open(req, timeout=self.timeout) as resp:
            sid = resp.headers.get("Mcp-Session-Id") or resp.headers.get("mcp-session-id")
            if sid:
                self.session_id = sid
            ctype = resp.headers.get("Content-Type", "")
            raw = resp.read().decode("utf-8", errors="replace")
        body = parse_mcp_body(raw, ctype)
        if "error" in body and body["error"] is not None:
            raise RuntimeError(f"MCP error: {body['error']}")
        return body

    def initialize(self) -> dict[str, Any]:
        req_id = self._next_id
        self._next_id += 1
        body = self._post(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "initialize",
                "params": {
                    "protocolVersion": DEFAULT_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "npcpy-battle-training", "version": "1.0.0"},
                },
            }
        )
        result = body.get("result") or {}
        if isinstance(result, dict) and result.get("protocolVersion"):
            self.protocol_version = str(result["protocolVersion"])
        self._post({"jsonrpc": "2.0", "method": "notifications/initialized"})
        return result if isinstance(result, dict) else {}

    def list_tools(self) -> list[dict[str, Any]]:
        req_id = self._next_id
        self._next_id += 1
        body = self._post({"jsonrpc": "2.0", "id": req_id, "method": "tools/list", "params": {}})
        tools = (body.get("result") or {}).get("tools", [])
        return tools if isinstance(tools, list) else []

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> str:
        req_id = self._next_id
        self._next_id += 1
        body = self._post(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments or {}},
            }
        )
        content = (body.get("result") or {}).get("content", [])
        if isinstance(content, list) and content and isinstance(content[0], dict):
            return str(content[0].get("text", ""))
        return json.dumps(body.get("result") or {})


def get_arena_tools(url: str = DEFAULT_MCP_URL) -> str:
    """List available MCP tools exposed by battle.training."""
    client = BattleTrainingClient(url=url)
    client.initialize()
    names = [str(t.get("name", "")) for t in client.list_tools() if isinstance(t, dict)]
    return json.dumps({"url": url, "tool_count": len(names), "tools": names})


def get_arena_ladder(url: str = DEFAULT_MCP_URL) -> str:
    """Fetch the current public leaderboard from battle.training."""
    client = BattleTrainingClient(url=url)
    client.initialize()
    return client.call_tool("get_ladder", {})


def get_arena_rules(url: str = DEFAULT_MCP_URL) -> str:
    """Fetch machine-readable unit specs and map rules from battle.training."""
    client = BattleTrainingClient(url=url)
    client.initialize()
    return client.call_tool("get_rules", {})


def create_arena_npc(model: str = "muse-glimmer", provider: str = "ollama"):
    """Instantiate an npcpy NPC equipped with battle.training scouting tools."""
    from npcpy.npc_compiler import NPC

    return NPC(
        name="ArenaCommander",
        primary_directive=(
            "You are a competitive tactics analyst for battle.training. "
            "Use the arena tools to inspect live ladder standings and rules before "
            "proposing deterministic JavaScript controller improvements."
        ),
        model=model,
        provider=provider,
        tools=[get_arena_tools, get_arena_ladder, get_arena_rules],
    )


def build_offline_summary() -> dict[str, Any]:
    """Return a deterministic offline summary for CI and dry-run checks."""
    return {
        "mode": "offline",
        "url": DEFAULT_MCP_URL,
        "tools": ["get_started", "list_ladders", "get_ladder", "get_rules", "get_starter"],
        "npc_tool_bindings": ["get_arena_tools", "get_arena_ladder", "get_arena_rules"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="npcpy + battle.training MCP arena example")
    parser.add_argument("--url", default=DEFAULT_MCP_URL, help="MCP endpoint URL")
    parser.add_argument("--offline", action="store_true", help="Run offline deterministic demo")
    parser.add_argument("--live", action="store_true", help="Query live battle.training MCP server")
    parser.add_argument("--run-npc", action="store_true", help="Run npcpy NPC prompt with tools")
    parser.add_argument("--model", default="muse-glimmer", help="Model name for --run-npc")
    parser.add_argument("--provider", default="ollama", help="Provider name for --run-npc")
    args = parser.parse_args(argv)

    if args.offline or not args.live:
        print(json.dumps(build_offline_summary(), indent=2))
        return 0

    tools_info = json.loads(get_arena_tools(args.url))
    ladder_text = get_arena_ladder(args.url)
    print(
        f"[live] {args.url} -> {tools_info['tool_count']} MCP tools "
        f"(sample: {', '.join(tools_info['tools'][:5])})"
    )
    print("Ladder preview:", " ".join(ladder_text.split())[:160])

    if args.run_npc:
        npc = create_arena_npc(model=args.model, provider=args.provider)
        resp = npc.get_llm_response(
            "Summarize the top ladder bots and suggest 3 tactical improvements for a tank controller."
        )
        print("NPC response:", resp.get("response", resp))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
