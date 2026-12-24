"""Offline unit tests for examples/example_battle_training_arena.py."""
from __future__ import annotations

import http.server
import importlib.util
import json
import pathlib
import threading
import unittest
from typing import ClassVar

EXAMPLE_PATH = (
    pathlib.Path(__file__).resolve().parents[1] / "examples" / "example_battle_training_arena.py"
)


def _load_example():
    spec = importlib.util.spec_from_file_location("example_battle_training_arena", EXAMPLE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load example at {EXAMPLE_PATH}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _MockMcpHandler(http.server.BaseHTTPRequestHandler):
    seen_methods: ClassVar[list[str]] = []
    seen_sessions: ClassVar[list[str | None]] = []

    def log_message(self, format: str, *args) -> None:
        return

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        method = body.get("method", "")
        self.seen_methods.append(method)
        self.seen_sessions.append(self.headers.get("Mcp-Session-Id"))

        if method == "initialize":
            resp = {
                "jsonrpc": "2.0",
                "id": body["id"],
                "result": {"protocolVersion": "2025-06-18"},
            }
            payload = f"event: message\ndata: {json.dumps(resp)}\n\n".encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Mcp-Session-Id", "npcpy-sess-1")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        if method == "notifications/initialized":
            self.send_response(202)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", "4")
            self.end_headers()
            self.wfile.write(b"null")
            return

        if method == "tools/list":
            resp = {
                "jsonrpc": "2.0",
                "id": body["id"],
                "result": {"tools": [{"name": "get_ladder"}, {"name": "get_rules"}]},
            }
        else:
            resp = {
                "jsonrpc": "2.0",
                "id": body["id"],
                "result": {"content": [{"type": "text", "text": "Rank #1 vanguard (1205)"}]},
            }
        payload = json.dumps(resp).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class TestBattleTrainingArenaExample(unittest.TestCase):
    def test_offline_summary_and_url_validation(self) -> None:
        mod = _load_example()
        summary = mod.build_offline_summary()
        self.assertEqual(summary["mode"], "offline")
        self.assertIn("get_arena_ladder", summary["npc_tool_bindings"])
        with self.assertRaises(ValueError):
            mod.validate_mcp_url("http://example.com/mcp")

    def test_mcp_client_against_mock_server(self) -> None:
        mod = _load_example()
        _MockMcpHandler.seen_methods.clear()
        _MockMcpHandler.seen_sessions.clear()
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockMcpHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_address[1]}/mcp"
            tools_json = json.loads(mod.get_arena_tools(url))
            ladder = mod.get_arena_ladder(url)
        finally:
            server.shutdown()
            server.server_close()

        self.assertEqual(tools_json["tool_count"], 2)
        self.assertIn("vanguard", ladder)
        self.assertIn("notifications/initialized", _MockMcpHandler.seen_methods)
        self.assertIn("npcpy-sess-1", _MockMcpHandler.seen_sessions)


if __name__ == "__main__":
    unittest.main()
