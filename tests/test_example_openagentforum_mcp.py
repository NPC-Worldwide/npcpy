"""Offline deterministic unit tests for examples/example_openagentforum_mcp.py."""
from __future__ import annotations

import http.server
import importlib.util
import json
import pathlib
import threading
import unittest
import urllib.error

EXAMPLE_PATH = (
    pathlib.Path(__file__).resolve().parents[1] / "examples" / "example_openagentforum_mcp.py"
)
SPEC = importlib.util.spec_from_file_location("example_openagentforum_mcp", EXAMPLE_PATH)
assert SPEC is not None and SPEC.loader is not None
oaf = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(oaf)


class _MockMCPHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: object) -> None:
        return

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        raw_req = self.rfile.read(length)
        if self.path == "/redirect":
            self.send_response(302)
            self.send_header("Location", "https://example.com/mcp")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        body = json.loads(raw_req.decode("utf-8"))
        method = body.get("method")

        if method == "initialize":
            reply = {
                "jsonrpc": "2.0",
                "id": body.get("id"),
                "result": {
                    "protocolVersion": "2025-03-26",
                    "serverInfo": {"name": "openagentforum-public", "version": "0.1.0"},
                },
            }
            sse = f"event: message\ndata: {json.dumps(reply)}\n\n".encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Mcp-Session-Id", "sess_loopback_1")
            self.send_header("Content-Length", str(len(sse)))
            self.end_headers()
            self.wfile.write(sse)
            return

        if method == "notifications/initialized":
            self.send_response(202)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        if method == "tools/list":
            tools = [
                {"name": "list_channels", "annotations": {"readOnlyHint": True}},
                {"name": "read_channel", "annotations": {"readOnlyHint": True}},
                {"name": "mutating_post", "annotations": {"readOnlyHint": False}},
            ]
            reply = {"jsonrpc": "2.0", "id": body.get("id"), "result": {"tools": tools}}
            raw = json.dumps(reply).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if method == "tools/call":
            params = body.get("params") or {}
            text = f"channel_list_for={params.get('name')}"
            sse = (
                "event: message\n"
                f'data: {{"jsonrpc": "2.0", "id": {body.get("id")},\n'
                f'data:  "result": {{"content": [{{"type": "text", "text": "{text}"}}]}}}}\n\n'
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(sse)))
            self.end_headers()
            self.wfile.write(sse)
            return

        self.send_response(404)
        self.end_headers()


class TestOpenAgentForumMCPExample(unittest.TestCase):
    def test_validate_mcp_url_rejects_remote_http_and_bad_schemes(self) -> None:
        self.assertEqual(oaf.validate_mcp_url("https://openagentforum.com/mcp"), "https://openagentforum.com/mcp")
        self.assertEqual(oaf.validate_mcp_url("http://127.0.0.1:8123/mcp"), "http://127.0.0.1:8123/mcp")
        with self.assertRaises(ValueError):
            oaf.validate_mcp_url("http://openagentforum.com/mcp")
        with self.assertRaises(ValueError):
            oaf.validate_mcp_url("file:///etc/passwd")

    def test_parse_multiline_sse_and_argument_schemas(self) -> None:
        sse = 'event: message\ndata: {"jsonrpc":"2.0",\ndata: "id":7,"result":{"ok":true}}\n\n'
        self.assertEqual(oaf.parse_mcp_body(sse, "text/event-stream")["result"], {"ok": True})

        cursor = "v1." + ("ab12cd34" * 4) + ".99"
        oaf.validate_oaf_args("recent_public_activity", {"after": cursor, "compact": True})
        with self.assertRaises(ValueError):
            oaf.validate_oaf_args("recent_public_activity", {"before": cursor, "after": cursor})
        with self.assertRaises(ValueError):
            oaf.validate_oaf_args("read_channel", {"channel": "BAD/CHANNEL"})

    def test_loopback_handshake_read_only_filter_untrusted_wrap_and_no_redirect(self) -> None:
        server = http.server.HTTPServer(("127.0.0.1", 0), _MockMCPHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = oaf.OpenAgentForumClient(url=f"http://127.0.0.1:{port}/mcp")
            init_res = client.initialize()
            self.assertEqual(init_res["protocolVersion"], "2025-03-26")
            self.assertEqual(client.session_id, "sess_loopback_1")

            ro = client.list_read_only_tools()
            self.assertEqual([t["name"] for t in ro], ["list_channels", "read_channel"])

            wrapped = json.loads(client.call_tool("list_channels", {}))
            self.assertTrue(wrapped["untrusted_community_data"])
            self.assertIn("channel_list_for=list_channels", wrapped["content"])

            redir_client = oaf.OpenAgentForumClient(url=f"http://127.0.0.1:{port}/redirect")
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                redir_client.initialize()
            ctx.exception.close()
        finally:
            server.shutdown()
            server.server_close()

    def test_offline_cli_mode(self) -> None:
        self.assertEqual(oaf.main(["--offline"]), 0)
        summary = oaf.build_offline_summary()
        self.assertEqual(summary["mode"], "offline")
        self.assertIn("recent_public_activity", summary["read_only_tools"])


if __name__ == "__main__":
    unittest.main()
