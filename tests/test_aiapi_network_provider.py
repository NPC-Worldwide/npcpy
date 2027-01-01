"""AI API (aiapi.network) routing tests with an in-memory HTTP transport."""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import httpx
import pytest

from npcpy.gen import response as response_module
from npcpy.gen.response import get_litellm_response
from npcpy.llm_funcs import get_llm_response, resolve_model_provider
from npcpy.npc_compiler import NPC, Agent, Team


@pytest.fixture(autouse=True)
def credentials(monkeypatch):
    monkeypatch.delenv("AIAPI_NETWORK_API_URL", raising=False)
    monkeypatch.setenv("AI_API_KEY", "aiapi-network-test")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-test")


@pytest.fixture
def requests_sent(monkeypatch):
    captured = []

    def handle_request(self, request):
        module = sys.modules[type(request).__module__.partition(".")[0]]
        body = json.loads(request.content)
        captured.append((str(request.url), request.headers["authorization"], body))
        return module.Response(200, json={
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 1,
            "model": body["model"],
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "Hello"},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5},
        })

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle_request)
    if "httpx2" in sys.modules:  # openai 3
        monkeypatch.setattr(sys.modules["httpx2"].HTTPTransport, "handle_request", handle_request)
    return captured


@pytest.mark.parametrize("entry", [get_llm_response, get_litellm_response])
@pytest.mark.parametrize(
    "model",
    [
        None,
        "glm-5.3-flash",
        "gpt-6.1-terra",
    ],
)
def test_chat_request(entry, model, requests_sent):
    result = entry("Say hello.", provider="aiapi-network", model=model, max_tokens=32)
    assert result["response"] == "Hello"
    [(url, authorization, body)] = requests_sent
    assert url == "https://api.aiapi.network/v1/chat/completions"
    assert authorization == "Bearer aiapi-network-test"
    assert body["model"] == (model or "deepseek-v4.1-flash")
    # LiteLLM renames the limit for gpt-* models.
    assert body.get("max_tokens", body.get("max_completion_tokens")) == 32


@pytest.mark.parametrize("entry", [get_llm_response, get_litellm_response])
def test_env_url_override(entry, requests_sent, monkeypatch):
    monkeypatch.setenv("AIAPI_NETWORK_API_URL", "https://env.example/v1")
    entry("Hi", provider="aiapi-network", model="glm-5.3-flash")
    [(url, authorization, body)] = requests_sent
    assert url == "https://env.example/v1/chat/completions"
    assert authorization == "Bearer aiapi-network-test"
    assert body["model"] == "glm-5.3-flash"


@pytest.mark.parametrize("entry", [get_llm_response, get_litellm_response])
def test_explicit_connection_overrides_the_environment(entry, requests_sent, monkeypatch):
    monkeypatch.setenv("AIAPI_NETWORK_API_URL", "https://env.example/v1")
    entry("Hi", provider="aiapi-network", api_url="https://explicit.example/v1", api_key="explicit")
    [(url, authorization, _)] = requests_sent
    assert url == "https://explicit.example/v1/chat/completions"
    assert authorization == "Bearer explicit"


@pytest.mark.parametrize("entry", [get_llm_response, get_litellm_response])
@pytest.mark.parametrize(
    "env_key, arg_key",
    [(None, None), ("", None), ("   ", None), (None, ""), (None, "   ")],
)
def test_rejects_missing_or_blank_key_before_completion(monkeypatch, entry, env_key, arg_key):
    if env_key is None:
        monkeypatch.delenv("AI_API_KEY")
    else:
        monkeypatch.setenv("AI_API_KEY", env_key)
    monkeypatch.setattr(response_module, "completion", lambda **kwargs: pytest.fail("unexpected completion"))
    with pytest.raises(ValueError, match="AI_API_KEY"):
        entry("Hello", provider="aiapi-network", api_key=arg_key)


def test_resolves_settings_only_from_matching_providers(monkeypatch):
    monkeypatch.setenv("AIAPI_NETWORK_API_URL", "https://env.example/v1")
    other = SimpleNamespace(provider="openai", model="other", api_key="other", api_url="https://other.example")
    team = SimpleNamespace(
        provider="aiapi-network",
        model="glm-5.3-flash",
        api_key="team",
        api_url="https://team.example/v1",
    )
    assert resolve_model_provider(provider="aiapi-network", npc=other) == (
        "deepseek-v4.1-flash", "aiapi-network", "https://env.example/v1", "aiapi-network-test"
    )
    assert resolve_model_provider(team=team) == (
        "glm-5.3-flash", "aiapi-network", "https://team.example/v1", "team"
    )
    assert resolve_model_provider(
        provider="aiapi-network",
        team=team,
        model="gpt-6.1-terra",
        api_url="https://explicit.example/v1",
        api_key="explicit",
    ) == ("gpt-6.1-terra", "aiapi-network", "https://explicit.example/v1", "explicit")


@pytest.mark.parametrize("base", ["aiapi-network", "kunavo"])
def test_matrix_uses_the_key_resolved_for_each_provider(monkeypatch, requests_sent, base):
    monkeypatch.setenv("KUNAVO_API_KEY", "kunavo-test")
    monkeypatch.setenv("KUNAVO_API_URL", "https://other.example/v1")
    result = get_llm_response(
        "Hello",
        provider=base,
        model="deepseek-v4.1-flash",
        matrix={"provider": ["aiapi-network", "kunavo"]},
    )
    assert len(result["runs"]) == 2
    assert [(url, auth) for url, auth, _ in requests_sent] == [
        ("https://api.aiapi.network/v1/chat/completions", "Bearer aiapi-network-test"),
        ("https://other.example/v1/chat/completions", "Bearer kunavo-test"),
    ]


@pytest.mark.parametrize("source", ["npc", "team"])
@pytest.mark.parametrize("model", [None, "specified"])
def test_switching_away_from_aiapi_network_keeps_connections_separate(monkeypatch, source, model):
    monkeypatch.setenv("AIRUB_API_KEY", "airub-test")
    monkeypatch.setenv("AIRUB_API_URL", "https://other.example/v1")
    saved = SimpleNamespace(
        provider="aiapi-network",
        model="deepseek-v4.1-flash",
        api_key="saved-key",
        api_url="https://saved.example/v1",
    )
    expected = resolve_model_provider(provider="airub", model=model)
    assert resolve_model_provider(provider="airub", model=model, **{source: saved}) == expected


@pytest.mark.parametrize("entry", [get_llm_response, get_litellm_response])
def test_openai_account_settings_are_not_sent(entry, monkeypatch):
    monkeypatch.setenv("OPENAI_ORG_ID", "org-other")
    monkeypatch.setenv("OPENAI_ORGANIZATION", "org-other")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "proj-other")
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "Authorization: Bearer other\nX-Other-Service: other")
    sent = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["content-length"]))
            sent.append({name.lower(): value for name, value in self.headers.items()})
            body = json.dumps({
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1,
                "model": "glm-5.3-flash",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "Hello"},
                    "finish_reason": "stop",
                }],
            }).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/v1"
        result = entry("Hi", provider="aiapi-network", model="glm-5.3-flash", api_url=url)
    finally:
        server.shutdown()
        server.server_close()

    assert result["response"] == "Hello"
    [headers] = sent
    assert headers["authorization"] == "Bearer aiapi-network-test"
    assert not {"openai-organization", "openai-project", "x-other-service"} & headers.keys()


@pytest.mark.parametrize("own, other", [("aiapi-network", "openai"), ("openai", "aiapi-network")])
def test_saved_connection_is_not_inherited_across_providers(tmp_path, own, other):
    (tmp_path / "helper.npc").write_text(
        f"name: helper\nprimary_directive: Help.\nmodel: example\nprovider: {own}\n"
    )
    saved = {"model": "other", "api_url": "https://saved.example/v1", "api_key": "saved-key"}
    team = Team(team_path=str(tmp_path), provider=other, **saved)
    agent = Agent(npc=NPC(name="saved", provider=other, **saved), provider=own)
    for npc in (team.npcs["helper"], agent):
        assert (npc.provider, npc.api_url, npc.api_key) == (own, None, None)

    same = Team(team_path=str(tmp_path), provider=own, **saved)
    assert same.npcs["helper"].api_key == "saved-key"
    assert Agent(npc=NPC(name="saved", provider=own, **saved)).api_key == "saved-key"


def test_another_providers_saved_key_is_never_sent(monkeypatch, requests_sent):
    monkeypatch.delenv("AI_API_KEY")
    saved = NPC(name="saved", provider="openai", model="other", api_key="saved-key")
    agent = Agent(npc=saved, provider="aiapi-network", model="glm-5.3-flash")
    with pytest.raises(ValueError, match="AI_API_KEY"):
        get_llm_response("Hi", npc=agent)
    assert requests_sent == []
