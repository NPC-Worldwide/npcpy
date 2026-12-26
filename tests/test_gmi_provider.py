"""GMI Cloud (provider="gmi") through LiteLLM: routing, streaming, tools, errors and explicit api_url.

Nothing here contacts a real provider. The api_url handling is shared, so other providers are covered too.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import httpx
import pytest

from npcpy import serve
from npcpy.llm_funcs import get_llm_response
from npcpy.npc_compiler import NPC, Team

MODEL = "deepseek-ai/DeepSeek-V4-Flash"
TOOLS = [{"type": "function", "function": {"name": "add", "parameters": {
    "type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}}}}]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append((self.path, self.headers["Authorization"], body))
        if body["model"] == "bad-key":
            return self._send(401, "application/json", json.dumps({"error": {"message": "invalid key"}}))
        message, finish = {"role": "assistant", "content": "hi"}, "stop"
        if body.get("tools"):
            call = {"index": 0, "id": "call_1", "type": "function",
                    "function": {"name": "add", "arguments": '{"a": 1, "b": 2}'}}
            message, finish = {"role": "assistant", "content": None, "tool_calls": [call]}, "tool_calls"
        reply = {"id": "x", "created": 1, "model": body["model"], "service_tier": "on_demand"}
        if body.get("stream"):
            events = "".join(
                "data: " + json.dumps({**reply, "object": "chat.completion.chunk", "choices": [
                    {"index": 0, "delta": delta, "finish_reason": reason}]}) + "\n\n"
                for delta, reason in ((message, None), ({}, finish))
            )
            return self._send(200, "text/event-stream", events + "data: [DONE]\n\n")
        self._send(200, "application/json", json.dumps({**reply, "object": "chat.completion", "choices": [
            {"index": 0, "message": message, "finish_reason": finish}]}))

    def _send(self, status, content_type, text):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(text.encode())))
        self.end_headers()
        self.wfile.write(text.encode())


@pytest.fixture
def server(monkeypatch):
    # A request that misses the local server must fail instead of leaving the machine.
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(name, "127.0.0.1")
    monkeypatch.setenv("GMI_API_KEY", "gmi-test-key")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.requests = []
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    httpd.url = f"http://127.0.0.1:{httpd.server_port}/v1"
    yield httpd
    httpd.shutdown()
    httpd.server_close()


def ask(server, **kwargs):
    return get_llm_response("hello", **{"model": MODEL, "provider": "gmi", "api_url": server.url, **kwargs})


def test_request_url_auth_and_model(server):
    assert ask(server)["response"] == "hi"
    path, auth, body = server.requests[0]
    assert (path, auth, body["model"]) == ("/v1/chat/completions", "Bearer gmi-test-key", MODEL)


def test_streaming(server):
    chunks = ask(server, stream=True)["response"]
    # npcpy appends its own usage event, a plain dict, after the provider chunks.
    assert "".join(c.choices[0].delta.content or "" for c in chunks if not isinstance(c, dict)) == "hi"
    assert server.requests[0][2]["stream"] is True


def test_tool_call(server):
    result = ask(server, tools=TOOLS, tool_map={"add": lambda a, b: a + b}, auto_process_tool_calls=True)
    assert result["tool_results"][0]["result"] == 3
    assert server.requests[0][2]["tools"][0]["function"]["name"] == "add"


def test_error_from_the_endpoint_is_raised(server):
    with pytest.raises(Exception, match="invalid key"):
        ask(server, model="bad-key")


@pytest.mark.parametrize("provider", ["deepseek", "groq", "openrouter", "mistral"])
def test_other_litellm_providers(server, provider):
    ask(server, provider=provider, model="some-model", api_key="k")
    assert server.requests[0][:2] == ("/v1/chat/completions", "Bearer k")


def test_default_endpoint_and_key(sent):
    assert first_request(sent, model=MODEL, provider="gmi") == ("api.gmi-serving.com", "ENV-GMI")


CORP = "api_url: http://corp.invalid/v1\n"
CORP_TEAM = "model: m\nprovider: openai-like\n" + CORP + "api_key: CORP-KEY\n"
GEMINI = "generativelanguage.googleapis.com"


@pytest.fixture
def sent(monkeypatch):
    """Record the host and key of each outgoing request without sending it."""
    requests = []

    def fake_send(client, request, **kwargs):
        headers = request.headers
        key = headers.get("authorization") or headers.get("x-api-key") or headers.get("x-goog-api-key") or ""
        requests.append((request.url.host, key.removeprefix("Bearer ")))
        raise RuntimeError("blocked")

    monkeypatch.setattr(httpx.Client, "send", fake_send)
    for name in ("GEMINI", "GMI", "DEEPSEEK", "GROQ", "OPENAI", "FLUENCE", "REQUESTY", "ORCAROUTER", "ATLASCLOUD"):
        monkeypatch.setenv(name + "_API_KEY", "ENV-" + name)
    for name in ("GEMINI_API_BASE", "GOOGLE_API_KEY", "FLUENCE_API_URL", "REQUESTY_API_URL",
                 "ORCAROUTER_API_URL", "ATLASCLOUD_API_URL"):
        monkeypatch.delenv(name, raising=False)
    return requests


def first_request(sent, **kwargs):
    with pytest.raises(Exception):
        get_llm_response("hello", **kwargs)
    return sent[0]


def load_team(tmp_path, ctx, npc):
    folder = tmp_path / "npc_team"
    folder.mkdir()
    (folder / "t.ctx").write_text(ctx)
    (folder / "a.npc").write_text("name: a\nprimary_directive: d\n" + npc)
    return Team(team_path=str(folder))


# Inherited api_url and api_key: each expected host and key is what the code did before explicit URLs
# were forwarded to every provider.
@pytest.mark.parametrize("ctx,npc,expected", [
    (CORP_TEAM, "", ("corp.invalid", "ENV-OPENAI")),
    (CORP_TEAM, "model: m\nprovider: fluence\n", ("corp.invalid", "ENV-FLUENCE")),
    (CORP_TEAM, "model: m\nprovider: gemini\n", (GEMINI, "ENV-GEMINI")),
    (CORP_TEAM, "model: m\nprovider: gmi\n", ("api.gmi-serving.com", "ENV-GMI")),
    ("model: m\n", "model: m\nprovider: gmi\n" + CORP, ("api.gmi-serving.com", "ENV-GMI")),
    ("model: m\n" + CORP, "model: m\nprovider: gemini\n", (GEMINI, "ENV-GEMINI")),
    ("model: m\n" + CORP, "model: m\nprovider: deepseek\n", ("api.deepseek.com", "ENV-DEEPSEEK")),
    ("model: m\n" + CORP, "model: m\nprovider: groq\n", ("api.groq.com", "ENV-GROQ")),
    ("model: m\n" + CORP, "model: m\nprovider: gmi\n", ("api.gmi-serving.com", "ENV-GMI")),
    ("model: m\nprovider: orcarouter\n" + CORP, "model: m\nprovider: orca\n", ("corp.invalid", "ENV-ORCAROUTER")),
    ("model: m\nprovider: atlascloud\n" + CORP, "model: m\nprovider: atlas\n", ("corp.invalid", "ENV-ATLASCLOUD")),
    ("model: m\n", "model: m\nprovider: gemini\n" + CORP, (GEMINI, "ENV-GEMINI")),
])
def test_inherited_endpoint_and_key_are_unchanged(sent, tmp_path, ctx, npc, expected):
    team = load_team(tmp_path, ctx, npc)
    assert first_request(sent, npc=team.npcs["a"], team=team) == expected


def corp_npc():
    return NPC(name="n", primary_directive="d", provider="openai-like", model="local",
               api_url="http://corp.invalid/v1", api_key="CORP-KEY")


@pytest.mark.parametrize("provider,expected", [
    ("fluence", ("corp.invalid", "CORP-KEY")),
    ("requesty", ("corp.invalid", "CORP-KEY")),
    ("orcarouter", ("corp.invalid", "CORP-KEY")),
    ("gemini", (GEMINI, "CORP-KEY")),
    ("deepseek", ("api.deepseek.com", "CORP-KEY")),
])
def test_overriding_the_npc_provider_is_unchanged(sent, provider, expected):
    assert first_request(sent, npc=corp_npc(), model="m", provider=provider) == expected


def test_explicit_api_url_wins_over_the_npc(sent):
    request = first_request(sent, npc=corp_npc(), model="m", provider="gmi", api_url="http://mine.invalid/v1")
    assert request == ("mine.invalid", "CORP-KEY")


@pytest.mark.parametrize("requested,expected", [
    (None, ("api.gmi-serving.com", "ENV-GMI")),
    ("http://mine.invalid/v1", ("mine.invalid", "ENV-GMI")),
])
@pytest.mark.parametrize("mode", ["chat", "tool_agent"])
def test_server_stream_forwards_only_the_requested_api_url(sent, monkeypatch, tmp_path, mode, requested, expected):
    npc = NPC(name="n", primary_directive="d", provider="gmi", model="m", api_url="http://corp.invalid/v1")
    monkeypatch.setattr(serve.app, "registered_teams", {"t": SimpleNamespace(npcs={"n": npc})}, raising=False)
    monkeypatch.setitem(serve.app.config, "DB_PATH", str(tmp_path / "history.db"))
    with serve.app.test_client() as client:
        client.post("/api/stream", json={
            "commandstr": "hello", "conversationId": "c", "npc": "n", "model": "m", "provider": "gmi",
            "executionMode": mode, "api_url": requested,
        }).get_data()
    assert sent[0] == expected
