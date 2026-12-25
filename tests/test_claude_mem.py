"""Tests for opt-in npcpy.memory.claude_mem integration."""

import http.server
import json
import socket
import threading
from typing import Any, Dict, List, Tuple
from urllib.parse import parse_qs, urlsplit

import pytest

from npcpy.memory.claude_mem import (
    CLAUDE_MEM_USER_AGENT,
    ClaudeMemClient,
    get_claude_mem_tools,
    parse_observation_ids,
    redact_metadata,
    redact_text,
    scrub_secrets,
    strip_private_tags,
)
from npcpy.npc_compiler import NPC
from npcpy.tools import auto_tools


class _MockWorkerState:
    def __init__(self) -> None:
        self.requests: List[Dict[str, Any]] = []
        self.search_response: Dict[str, Any] = {
            "observations": [],
            "sessions": [],
            "prompts": [],
            "totalResults": 0,
            "query": "",
        }
        self.semantic_response: Dict[str, Any] = {"context": "", "count": 0}
        self.timeline_response: Dict[str, Any] = {
            "content": [{"type": "text", "text": ""}]
        }
        self.batch_response: Any = {"observations": []}
        self.save_response: Dict[str, Any] = {"id": 99, "status": "saved"}
        self.health_response: Dict[str, Any] = {"status": "ok", "version": "17.18.1"}
        self.force_status: Dict[str, int] = {}
        self.raw_override: Dict[str, bytes] = {}


def _start_mock_server(
    state: _MockWorkerState,
) -> Tuple[str, http.server.ThreadingHTTPServer, threading.Thread]:
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _handle(self, method: str) -> None:
            parsed = urlsplit(self.path)
            content_len = int(self.headers.get("Content-Length", "0") or "0")
            raw_body = self.rfile.read(content_len) if content_len > 0 else b""
            body_json = None
            if raw_body:
                body_json = json.loads(raw_body.decode("utf-8"))

            headers_lower = {k.lower(): v for k, v in self.headers.items()}
            state.requests.append(
                {
                    "method": method,
                    "path": parsed.path,
                    "query": parse_qs(parsed.query, keep_blank_values=True),
                    "headers": headers_lower,
                    "body": body_json,
                }
            )

            if parsed.path in state.raw_override:
                payload = state.raw_override[parsed.path]
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            if parsed.path in state.force_status:
                code = state.force_status[parsed.path]
                self.send_response(code)
                if 300 <= code < 400:
                    self.send_header("Location", "http://evil.example.com/steal")
                self.end_headers()
                return

            if parsed.path == "/api/health" and method == "GET":
                resp = state.health_response
            elif parsed.path == "/api/search" and method == "GET":
                resp = state.search_response
            elif parsed.path == "/api/context/semantic" and method == "POST":
                resp = state.semantic_response
            elif parsed.path == "/api/timeline" and method == "GET":
                resp = state.timeline_response
            elif parsed.path == "/api/observations/batch" and method == "POST":
                resp = state.batch_response
            elif parsed.path == "/api/memory/save" and method == "POST":
                resp = state.save_response
            else:
                self.send_response(404)
                self.end_headers()
                return

            encoded = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            self._handle("GET")

        def do_POST(self) -> None:
            self._handle("POST")

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    return f"http://{host}:{port}", server, thread


@pytest.fixture()
def mock_worker():
    state = _MockWorkerState()
    url, server, thread = _start_mock_server(state)
    try:
        yield url, state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


class TestRedactionAndSecrets:
    def test_nested_case_insensitive_and_reconstructed_private_tags(self):
        assert strip_private_tags("<private>secret</private>") == ""
        assert strip_private_tags("keep <PRIVATE>secret</PRIVATE> end") == "keep  end"
        assert (
            strip_private_tags(
                "a <Private attr='1'>outer <private>inner</private> tail</pRiVaTe> b"
            )
            == "a  b"
        )
        # Reconstructed tag attack
        assert strip_private_tags("<pri<private>x</private>vate>leaked") == ""
        assert (
            strip_private_tags("ok <<private>x</private>private>hidden</private>")
            == "ok "
        )
        assert strip_private_tags("<pri</private>vate>hidden") == ""

    def test_unclosed_private_tag_redacts_to_eof(self):
        assert (
            strip_private_tags("public part <private>secret until end")
            == "public part "
        )
        assert (
            strip_private_tags("ok <private>a <private>b</private> still unclosed")
            == "ok "
        )
        assert strip_private_tags("<PRIVATE>all secret") == ""

    def test_scrubs_bearer_and_api_keys_case_insensitively(self):
        sample = (
            "Authorization: bearer eyJhbGciOiJIUzI1NiJ9.abc.def\n"
            "ALT: BEARER tok_xyz_123\n"
            "openai=sk-proj-abc1234567890\n"
            "gh1=ghp_1234567890abcdef\n"
            "gh2=gho_abcdef1234567890\n"
            "gh3=github_pat_1234567890abcdef\n"
            "google=AIzaSyDummyKey123456789\n"
            "aws=AKIAIOSFODNN7EXAMPLE\n"
            "slack=xoxb-1234567890-abcdef\n"
            "slack2=xoxp-1234567890-abcdef\n"
            "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA...\n-----END RSA PRIVATE KEY-----\n"
            "-----BEGIN OPENSSH PRIVATE KEY-----\ntruncated_key_body"
        )
        cleaned = scrub_secrets(sample)
        for secret_fragment in (
            "eyJhbGciOiJIUzI1NiJ9",
            "tok_xyz_123",
            "sk-proj-abc1234567890",
            "ghp_1234567890abcdef",
            "gho_abcdef1234567890",
            "github_pat_1234567890abcdef",
            "AIzaSyDummyKey123456789",
            "AKIAIOSFODNN7EXAMPLE",
            "xoxb-1234567890-abcdef",
            "xoxp-1234567890-abcdef",
            "MIIEowIBAAKCAQEA",
            "truncated_key_body",
        ):
            assert secret_fragment not in cleaned

    def test_recursive_metadata_redaction(self):
        meta = {
            "<private>secret_key</private>": "sk-1234567890abcdef",
            "nested": {
                "header": "Bearer supersecrettoken123",
                "tags": ["ok", "<Private>hidden</Private>", "ghp_secret12345678"],
            },
            "count": 3,
            "flag": True,
        }
        redacted = redact_metadata(meta)
        assert "[REDACTED]" in redacted
        assert "secret_key" not in str(redacted)
        assert "sk-1234567890abcdef" not in str(redacted)
        assert "supersecrettoken123" not in str(redacted)
        assert "hidden" not in str(redacted)
        assert "ghp_secret12345678" not in str(redacted)
        assert redacted["nested"]["tags"][0] == "ok"
        assert redacted["count"] == 3
        assert redacted["flag"] is True


class TestSecurityAndValidation:
    @pytest.mark.parametrize("bad_project", [None, "", "   ", "\t\n", 123])
    def test_project_fails_closed_before_network(self, mock_worker, bad_project):
        url, state = mock_worker
        client = ClaudeMemClient(base_url=url)

        with pytest.raises(ValueError):
            client.search("auth", project=bad_project)
        with pytest.raises(ValueError):
            client.semantic_search("auth", project=bad_project)
        with pytest.raises(ValueError):
            client.timeline(project=bad_project, anchor=1)
        with pytest.raises(ValueError):
            client.get_observations([1], project=bad_project)
        with pytest.raises(ValueError):
            client.recall("auth", project=bad_project)
        with pytest.raises(ValueError):
            client.save("note", project=bad_project)
        with pytest.raises(ValueError):
            get_claude_mem_tools(project=bad_project, base_url=url)

        assert state.requests == []

    @pytest.mark.parametrize(
        "bad_url",
        [
            "",
            "   ",
            "ftp://127.0.0.1:37777",
            "http://example.com:37777",
            "http://0.0.0.0:37777",
            "http://192.168.1.50:37777",
            "http://user:pass@127.0.0.1:37777",
            "http://127.0.0.1:37777?x=1",
        ],
    )
    def test_loopback_url_validation(self, bad_url):
        with pytest.raises(ValueError):
            ClaudeMemClient(base_url=bad_url)

    def test_loopback_variants_and_allow_remote(self):
        c1 = ClaudeMemClient(base_url="http://127.0.0.1:37777")
        c2 = ClaudeMemClient(base_url="http://localhost:37777")
        c3 = ClaudeMemClient(base_url="http://[::1]:37777")
        c4 = ClaudeMemClient(base_url="https://mem.internal:37777", allow_remote=True)
        assert c1.base_url == "http://127.0.0.1:37777"
        assert c2.base_url == "http://localhost:37777"
        assert c3.base_url == "http://[::1]:37777"
        assert c4.base_url == "https://mem.internal:37777"

    def test_headers_no_browser_headers_and_optional_token(self, mock_worker):
        url, state = mock_worker
        client = ClaudeMemClient(base_url=url, token="tok-secret-999")
        res = client.search("jwt", project="npcpy")
        assert res["ok"] is True

        req = state.requests[-1]
        assert req["headers"]["user-agent"] == CLAUDE_MEM_USER_AGENT
        assert req["headers"]["x-claude-mem-token"] == "tok-secret-999"
        assert req["headers"]["authorization"] == "Bearer tok-secret-999"
        for forbidden in (
            "origin",
            "referer",
            "sec-fetch-site",
            "sec-fetch-mode",
            "sec-fetch-dest",
        ):
            assert forbidden not in req["headers"]

    def test_redirects_disabled_and_response_bounded(self, mock_worker):
        url, state = mock_worker
        state.force_status["/api/search"] = 302
        client = ClaudeMemClient(base_url=url)
        res = client.search("jwt", project="npcpy")
        assert res["ok"] is False
        assert res["observations"] == []

        state.force_status.clear()
        state.raw_override["/api/health"] = b'{"status":"' + (b"x" * 2048) + b'"}'
        small_client = ClaudeMemClient(base_url=url, max_response_bytes=256)
        health = small_client.health()
        assert health["ok"] is False
        assert "byte limit" in health["error"]


class TestWorkerProtocolInvariants:
    def test_health_search_batch_and_project_filtering(self, mock_worker):
        url, state = mock_worker
        state.search_response = {
            "observations": [
                {"id": 10, "project": "proj-a", "title": "Auth decision"},
                {"id": 11, "project": "proj-b", "title": "Leaked other project"},
                {"id": 12, "project": None, "title": "Unscoped leak"},
            ],
            "sessions": [
                {"id": "s1", "project": "proj-a"},
                {"id": "s2", "project": "proj-b"},
            ],
            "prompts": [
                {"id": "p1", "project": "proj-a"},
                {"id": "p2", "project": ""},
            ],
            "totalResults": 7,
            "query": "auth",
        }
        # Also test raw JSON array shape tolerance for /api/observations/batch
        state.batch_response = [
            {"id": 10, "project": "proj-a", "text": "Use PKCE"},
            {"id": 11, "project": "proj-b", "text": "Leaked batch"},
        ]

        client = ClaudeMemClient(base_url=url)
        assert client.health()["ok"] is True

        sr = client.search("auth", project="proj-a", limit=5, memory_type="observation")
        assert sr["ok"] is True
        assert [o["id"] for o in sr["observations"]] == [10]
        assert [s["id"] for s in sr["sessions"]] == ["s1"]
        assert [p["id"] for p in sr["prompts"]] == ["p1"]
        assert sr["totalResults"] == 3

        search_req = [r for r in state.requests if r["path"] == "/api/search"][0]
        assert search_req["query"]["format"] == ["json"]
        assert search_req["query"]["project"] == ["proj-a"]
        assert search_req["query"]["type"] == ["observation"]

        br = client.get_observations([10, 11], project="proj-a", limit=5)
        assert br["ok"] is True
        assert [o["id"] for o in br["observations"]] == [10]

        batch_req = [
            r for r in state.requests if r["path"] == "/api/observations/batch"
        ][0]
        assert batch_req["body"]["countAccess"] is False
        assert batch_req["body"]["ids"] == [10, 11]
        assert batch_req["body"]["project"] == "proj-a"

    def test_semantic_min_length_and_id_parsing(self, mock_worker):
        url, state = mock_worker
        client = ClaudeMemClient(base_url=url)

        for short_q in ("", "a", "ab", "  ab  "):
            res = client.semantic_search(short_q, project="proj-a")
            assert res["ok"] is True
            assert res["skipped"] is True
            assert res["ids"] == []
        assert state.requests == []

        state.semantic_response = {
            "context": "## Relevant Past Work\n- #123 JWT design\n- #456 Refresh rotation\n- #123 duplicate",
            "count": 2,
        }
        res = client.semantic_search("jwt refresh", project="proj-a", limit=4)
        assert res["ok"] is True
        assert res["ids"] == [123, 456]
        sem_req = state.requests[-1]
        assert sem_req["body"] == {
            "q": "jwt refresh",
            "project": "proj-a",
            "limit": 4,
            "format": "index",
        }

    def test_timeline_anchor_xor_query(self, mock_worker):
        url, state = mock_worker
        client = ClaudeMemClient(base_url=url)

        # Neither provided -> fail closed
        with pytest.raises(ValueError):
            client.timeline(project="proj-a")
        # Both provided -> fail closed
        with pytest.raises(ValueError):
            client.timeline(project="proj-a", anchor=12, query="auth")
        assert state.requests == []

        state.timeline_response = {
            "content": [{"type": "text", "text": "Timeline around #12 -> #13 -> #14"}]
        }
        tl1 = client.timeline(
            project="proj-a", anchor=12, depth_before=2, depth_after=4
        )
        assert tl1["ok"] is True
        assert tl1["ids"] == [12, 13, 14]
        req1 = state.requests[-1]
        assert "anchor" in req1["query"] and "query" not in req1["query"]

        tl2 = client.timeline(project="proj-a", query="auth")
        assert tl2["ok"] is True
        req2 = state.requests[-1]
        assert "query" in req2["query"] and "anchor" not in req2["query"]

    def test_recall_three_step_with_semantic_fallback(self, mock_worker):
        url, state = mock_worker
        state.search_response = {
            "observations": [],
            "sessions": [],
            "prompts": [],
            "totalResults": 0,
        }
        state.semantic_response = {"context": "- #42 Rotate signing keys", "count": 1}
        state.timeline_response = {
            "content": [{"type": "text", "text": "#41 Prev\n#42 Rotate signing keys"}]
        }
        state.batch_response = {
            "observations": [
                {"id": 42, "project": "proj-a", "text": "Rotate keys monthly"}
            ]
        }

        client = ClaudeMemClient(base_url=url)
        out = client.recall("signing key rotation", project="proj-a", limit=5)

        assert out["ok"] is True
        assert out["ids"] == [42]
        assert out["observations"] == [
            {"id": 42, "project": "proj-a", "text": "Rotate keys monthly"}
        ]
        assert "#42 Rotate signing keys" in out["timeline_text"]

        paths = [r["path"] for r in state.requests]
        assert paths == [
            "/api/search",
            "/api/context/semantic",
            "/api/timeline",
            "/api/observations/batch",
        ]
        batch_req = state.requests[-1]
        assert batch_req["body"]["countAccess"] is False

    def test_save_redacts_and_skips_when_empty(self, mock_worker):
        url, state = mock_worker
        client = ClaudeMemClient(base_url=url)

        skipped = client.save(
            "<private>only private secret</private>", project="proj-a"
        )
        assert skipped["ok"] is True
        assert skipped["saved"] is False
        assert skipped["skipped"] is True
        assert state.requests == []

        saved = client.save(
            text="Keep this note <private>drop</private> key=sk-1234567890abcd",
            project="proj-a",
            title="Title Bearer mysecretjwt.123",
            metadata={"token": "ghp_1234567890abcdef", "<private>k</private>": "ok"},
            cwd="/tmp/work",
        )
        assert saved["ok"] is True
        assert saved["saved"] is True
        req = state.requests[-1]
        assert req["path"] == "/api/memory/save"
        assert "drop" not in req["body"]["text"]
        assert "sk-1234567890abcd" not in req["body"]["text"]
        assert "mysecretjwt.123" not in req["body"]["title"]
        assert "ghp_1234567890abcdef" not in json.dumps(req["body"]["metadata"])
        assert req["body"]["project"] == "proj-a"
        assert req["body"]["cwd"] == "/tmp/work"


class TestOfflineGracefulDegradation:
    def test_unreachable_worker_returns_offline_dict(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", 0))
        unused_port = sock.getsockname()[1]
        sock.close()

        client = ClaudeMemClient(
            base_url=f"http://127.0.0.1:{unused_port}", timeout=0.5
        )
        assert client.health()["ok"] is False
        assert client.search("x", project="proj")["ok"] is False
        assert client.semantic_search("long query", project="proj")["ok"] is False
        assert client.timeline(project="proj", anchor=1)["ok"] is False
        assert client.get_observations([1], project="proj")["ok"] is False
        assert client.recall("long query", project="proj")["ok"] is False
        assert client.save("note", project="proj")["saved"] is False

    def test_non_2xx_and_malformed_json_degrade_gracefully(self, mock_worker):
        url, state = mock_worker
        state.force_status["/api/search"] = 503
        state.raw_override["/api/health"] = b"not-json{"

        client = ClaudeMemClient(base_url=url)
        health = client.health()
        assert health["ok"] is False
        search = client.search("abc", project="proj")
        assert search["ok"] is False
        assert search["observations"] == []


class TestNpcPyToolIntegration:
    def test_tools_compatible_with_auto_tools_and_npc(self, mock_worker):
        url, state = mock_worker
        state.search_response = {
            "observations": [{"id": 7, "project": "demo-app", "title": "Init"}],
            "sessions": [],
            "prompts": [],
            "totalResults": 1,
        }
        state.batch_response = {
            "observations": [{"id": 7, "project": "demo-app", "text": "Init complete"}]
        }

        tools = get_claude_mem_tools(project="demo-app", base_url=url)
        schema, tool_map = auto_tools(tools)
        assert len(schema) == 5
        assert set(tool_map.keys()) == {
            "claude_mem_search",
            "claude_mem_timeline",
            "claude_mem_get_observations",
            "claude_mem_recall",
            "claude_mem_save",
        }

        npc = NPC(
            name="memory-assistant",
            primary_directive="Help with project memory.",
            tools=tools,
        )
        assert len(npc.tools) == 5
        recalled = npc.tool_map["claude_mem_recall"](
            "init", limit=3, include_timeline=False
        )
        assert recalled["ok"] is True
        assert recalled["observations"][0]["id"] == 7

        read_only_tools = get_claude_mem_tools(
            project="demo-app", base_url=url, include_save=False
        )
        assert [fn.__name__ for fn in read_only_tools] == [
            "claude_mem_search",
            "claude_mem_timeline",
            "claude_mem_get_observations",
            "claude_mem_recall",
        ]

    def test_parse_observation_ids_helper(self):
        assert parse_observation_ids(
            "- #123 alpha\n- foo#999 ignore\n- #45 beta #123"
        ) == [123, 45]
        assert (
            redact_text("hi <private>secret</private> sk-1234567890")
            == "hi  [REDACTED]"
        )
